# CUDA AV1 video encoder

The `av1gpu-video` executable accepts full-range BT.709 planar 8-bit 4:2:0 frames on standard input
and writes AV1 Main profile to IVF. Width and height must be multiples of eight and at least 16.
It uses CUDA for the video compression work. The host handles input, scheduling, frame headers and
file output. NVENC is independent of this path.

The [file converter](../tools/encode.py) uses FFmpeg to decode and normalize source files. It passes
the raw frames to this executable, verifies the resulting packet boundaries, then copies the AV1
video into an optional MKV or MP4 container with audio from the input. No AV1 re-encode occurs
during muxing. Both paths use BT.709 primaries and matrix coefficients. Video defaults to the
BT.709 transfer function. The file converter preserves explicit sRGB transfer, and the raw
CLI accepts `--transfer srgb` for those sources. The converter honors the FCC input matrix.
For odd dimensions it pads in 4:4:4 so the final source row and column survive.
When the input transfer or primaries need conversion, the intermediate is 12-bit
4:4:4 and FFmpeg's `colorspace` filter converts the samples before downsampling.
Explicit range tags take precedence over pixel-format defaults, and `--input-range`
overrides both. A limited-range `yuvj*` source first passes through the corresponding
planar YUV format with its sample values and chroma layout intact. This lets FFmpeg
apply the requested range once. Limited RGB channels are expanded before conversion to YUV.

The IVF time base has whole-frame ticks. For an audio lead, the converter shifts
audio on its finer input clock and restores the offset on the muxer's output
clock. This preserves fractional-frame leads and avoids trimming early audio.

## CUDA inter frames

The `--pframes` path uses 64×64 superblocks, seven-bit order hints, uniform tiles and one
temporal unit per displayed frame. The encoder selects the minimum legal tile layout by default.
Explicit layouts support up to 64 tiles. The CLI and file converter limit each side to 65,535 pixels
and the frame to 33,686,018 luma samples. Actual capacity also depends on available GPU memory. The implementation lives under
[encoder/apps](../third_party/av1gpu/encoder/apps).

At each sequence header, `encoder/src/video_level.h` estimates a Main tier level from the
dimensions, rational frame rate, tile layouts, reference schedule and requested payload rate.
It reserves header capacity for hidden pictures waiting to be displayed. At ordinary video
rates the 50 fps examples use level 4.1 for 1920×1080 and level 5.1 for 3840×2160. If no
listed level fits, the level index is 31. This nominal tag does not certify the decoder buffer
model or limit actual bitrate peaks. Fixed quantizers have no requested payload rate.
See [AV1 Annex A](https://aomediacodec.github.io/av1-spec/#levels).

1. **Read and upload.** A reader thread computes subsampled luma block sums for shot detection and
   reuses raw frame buffers. Uploads use pinned staging memory on a separate stream. Ready and
   consumed events protect both staging buffers and device slots. Rotating the slots with the pending
   queue keeps filter neighbors resident for later use as source frames. A bounded history supplies
   past neighbors at the end of a shot. A keyframe resets that history.
2. **Measure activity.** `pframe_lookahead.cu` builds 8×8 luma means and measures residual changes
   after local alignment over each 64×64 region. A smooth camera pan can produce large raw
   differences while remaining predictable. `pframe_policy.h` combines the aligned residual and
   affected area to control reference spacing, filtering, motion precision and search effort.
3. **Schedule references.** A mini-GOP codes its last picture first as a hidden alternate reference.
   Midpoint subdivision produces the other reference pictures. Display uses show-existing frames
   in source order. Each layer gets a Q index derived from the anchor. Applying the offset before
   clamping to the valid range preserves control at low bitrates. Legacy mode retains the original
   fixed-Q policy and can use an overlay.
4. **Filter sources.** `pframe_temporal.cu` aligns neighbors at fractional-pixel resolution. Warp
   reductions preserve deterministic tie breaking. The two chroma planes share a separable filter
   design that retains full precision through the horizontal pass. A bounded luma correction can
   counteract smoothing before rounding. Selected interior references use a smaller filter window.
   Only original source pictures enter these windows. A detected cut terminates the window.
5. **Project motion.** `pframe_motion.cu` stores previous vectors and distances on the GPU. A scatter
   pass chooses the winner for each destination 8×8 cell using source priority and raster order.
   A gather pass computes only requested planes. Search and entropy coding see the same vectors.
   The scalar reference remains available for CPU entropy coding and regression tests.
6. **Choose prediction.** Hierarchical searches estimate motion for LAST, ALTREF and optionally
   ALTREF2. Single predictions compete with compound averages. `pframe_search.cu` jointly refines
   vector pairs and can screen eighth-pixel offsets from existing quarter-pixel phase planes.
   Reconstruction uses the exact AV1 interpolation filters. Frame flags, predictor precision,
   motion symbol costs and both entropy backends share the same precision decision.
7. **Allocate bits.** `pframe_quant.cu` compares motion-search error with spatial texture, centers
   these measurements per picture, and quantizes local offsets in steps of four within ±24 Q indices.
   The chosen Q and corresponding rate multiplier are used for block evaluation and refinement.
   The delta-Q writer respects tile resets and skipped unsplit superblocks. The
   [AV1 decoding specification](https://aomediacodec.github.io/av1-spec/) defines those syntax rules.
8. **Reconstruct and filter.** The mode search compares square and rectangular partitions, transform
   types and depths, skip, intra and inter candidates by rate and distortion. On busy scenes, final
   refinement can revisit the reference choice using actual neighboring predictor stacks. Disabled
   partition searches issue no kernels. Deblocking, CDEF and Wiener restoration run on the device.
9. **Code the bitstream.** An independent stream builds block lists, context maps and symbol records.
   Parallel prefix sums find offsets inside each superblock and a warp scans superblock totals in tile
   order. The default host writer range-codes packed records, assembles OBUs and closes each temporal
   unit. Fully CPU and fully GPU entropy alternatives remain available. There are two slots
   for frames awaiting entropy coding. The selected backend allocates only the tile buffers
   or packed symbol records it needs. Each block can store 192 metadata records plus 15
   records per luma pixel for the three planes. The coefficient bound covers 16-bit levels,
   base-range and Golomb symbols and the overhead of 4×4 transforms. Overflow flags prevent
   the packing pass from reading a failed block. The host range coder can grow its output
   from the actual symbol count before updating the CDF. GPU tile capacity is proportional
   to the number of superblocks in the tile, including uneven last rows and columns.

## Quality mode

Quality is the default for `--pframes` in 2.0. These decisions use source statistics and actual
coded bytes. The encoder never reads benchmark labels, decoder scores or an SVT stream.

- **Reference spacing.** Quality ABR chooses a hierarchy once per key interval. In active
  scenes it can spread the cost of an anchor over 16 displayed pictures. At four megapixels
  and above this requires fewer than 0.016 target bits per pixel per frame. On smaller
  frames it requires fewer than 0.060 and evidence that block alignment predicts motion
  well. The encoder leaves shorter intervals and explicit group sizes alone.
- **Reference history.** In active scenes the previous two group anchors can both predict the
  next one. An older picture can contain useful detail that a foreground object hid in the latest
  picture. The allocator excludes both occupied slots, releases the older one on the next group
  and clears history at a keyframe or single-picture group. Groups longer than 16 pictures keep
  the original allocation. Motion projection uses signed distances from the frame order hints.
- **Temporal filtering.** `pframe_temporal.cu` combines subpixel registration, neighborhood
  error, local noise estimates and a bounded correction in spatial frequency bands. Predictable
  scenes subtract a share of the estimated noise energy from the matching error. Fast motion
  uses separate weights for keyframes, group anchors and intermediate references. Selected
  non-reference pictures use one neighbor on either side when available. The filter
  uses original neighbors and writes the source for normal AV1 coding. Moving references
  also check chroma agreement before averaging a neighbor. At four megapixels and above,
  a coarse group anchor can use up to five neighbors on either side. A coarse keyframe
  gets lighter luma filtering and keeps the original chroma planes. The motion test, shot
  length and base quantizer limit that policy to active sequences.
  At coarse quantizers the filter compares local color differences in the current picture
  and its aligned estimate. A shared U/V gain restores contrast where those differences
  agree, bounded by local source and temporal sample extrema. Below four megapixels,
  successive neighbors use 16×16 grids offset by eight pixels to reduce common block
  boundaries. Each neighbor is searched once. The first pass stores fractional estimates
  and weights in the existing temporary planes before combining them in the second pass.
- **Dependency analysis.** `pframe_dependency.cu` matches 16×16 regions on reduced luma
  planes and uses transform-domain errors to estimate reusable detail. A reverse traversal
  propagates fixed-point contributions through the predicted hierarchy. Only the current
  group's 64×64 scores are exported. If consecutive windows cover the same future pictures
  with the same dimensions and addresses, the next call can reuse that part of the analysis.
  The [SVT temporal dependency model](https://github.com/AOMediaCodec/SVT-AV1/blob/main/Docs/Appendix-TPL.md)
  describes the underlying idea of pricing future reconstruction errors.
- **Spatial allocation.** `pframe_key.cu` evaluates a reversed reference group and compares
  4×4 local means across time. Persistence and detail guide the keyframe Q map. On inter
  pictures, `pframe_quant.cu` combines future use with motion error and texture. The more durable
  references can signal superblock Q changes. Short-lived pictures keep one Q index and vary
  the local rate multiplier, saving delta syntax. `--pf-no-aq` bypasses these maps. At high
  Q, positive keyframe offsets are reduced to avoid losing detail in less reused areas.
  Moving references at four megapixels or above use a small histogram of the two chroma
  channels to reserve bits for regions with distinctive color. The first two moving
  reference layers can signal a shared U/V AC delta down to −7. Block evaluation, intra
  reconstruction and final coefficient decisions all use the same signaled offset.
- **Inter search.** `pframe_rd.cu` uses an immutable candidate snapshot. It evaluates motion
  predictors, single and paired offsets, a clipped 4×4 Walsh–Hadamard error and vector signaling
  costs. A warp checks each distinct proposal in the original order. It can stop the
  evaluation as soon as a conservative lower bound reaches the current winner's cost.
  Larger pictures refresh the 64×64 motion field before refining the smaller partitions.
  On upper references the search discounts correctable brightness shifts within a 4×4
  region. A second partition pass uses the selected grid as the predictor neighborhood.
- **Implicit motion.** At coarse quantizers, `pframe_reuse.cu` revisits intact skipped
  superblocks on selected intermediate and disposable pictures. The implicit AV1 compound
  predictor depends on decisions to the left and above, including the above-right neighbor.
  GPU blocks claim rows after admission and publish completed columns with device-scope
  atomics. Each proposal compares the exact rounded reconstruction on all three planes with
  a conservative estimate of the saved syntax. A final range check in `pframe_mv_guard.cuh`
  rejects unrepresentable motion-vector differences. It tries legal alternative predictors
  first, then uses intra DC for complete blocks or a clipped LAST prediction at an edge or
  when intra is off.
  `pframe_packed.cuh` reads groups of four samples, with separate handling of unaligned
  addresses and borders. Exact reconstruction still uses AV1 interpolation.
- **Final coefficients.** `pframe_trellis.cu` refines the selected inter transforms on the GPU,
  accounting for coefficient magnitudes, neighboring probability contexts and end-of-block
  signaling. A low-frequency weighting helps preserve large features and smooth gradients.
  If the final luma transform changes the implied chroma transform, both chroma planes are
  recomputed. At Q index 248 and above the pass respects an existing skip choice.
  Block skip flags and transform types are updated before entropy coding.
- **Restoration.** `pframe_restoration.cu` reduces Wiener statistics in parallel. Larger units
  share statistics across subregions while preserving the deblocked samples required across
  stripe boundaries. For 256-sample units a warp evaluates 512 legal outer and middle
  tap pairs and chooses the closest legal inner tap for each pair. This minimizes the
  regularized quadratic cost for one direction with the other fixed. The header, unit
  traversal and entropy writer use the same unit size. Non-reference pictures at Q index
  255 can omit Wiener restoration. On moving references the strengths of the chroma
  filters are selected against the original U/V planes.

## Average bitrate and short shots

`pframe_rate.h` controls AV1 payload bits. A 64-bit counter in the writer records emitted bytes.
A group boundary waits for outstanding writes before feeding the total back to rate control.
The controller tracks keyframe cost separately and adapts the local log-rate slope from completed
inter groups. It shortens the repayment horizon at EOF and reserves bits for a mandatory trailing
keyframe. A group with a one-frame tail can be split into two usable groups.

For Quality ABR, `pframe_forecast.cu` registers a pair of raw luma frames every eight pictures.
Near-term error is compared with the expected cost of the rest of the shot. Predictable camera
moves instead use changes of the reader's existing block means over four and eight frames.
The moving and predictable windows are limited to 128 and 240 frames respectively, with a
960 MiB limit on raw frames requested by that forecast. Upload staging, the reader queue,
codec working buffers and other lookahead requirements use additional memory. This is an
offline encoder and can wait several seconds of source time before producing a frame.

The input is read once. For an unusually short interval, the first keyframe can be requantized
up to twice on the same resident source before emission. Only the emitted reconstruction becomes
a reference. Quality checks up to 61 pictures at a keyframe so a short
predictable shot can reserve enough bits for inter frames. The lookahead needs neither seeking nor
the input duration. If two moving layers would exceed the maximum Q index of 255,
their distinct rate multipliers still preserve their relative priorities.
The feedback horizon is adjustable with `--rc-buffer`. It provides
an average target without a hard peak or buffer guarantee. Single pictures and nearly constant or
exceptionally complex sources may be outside the attainable rate range.

## Validation and scope

Run `python tests/check_color.py` with FFmpeg on PATH to verify the converter’s samples
without a GPU. It checks linear gray, FCC red, SDR primaries and transfer, limited RGB,
fine color detail, shadow precision and padding. `tests/check_cli.py` checks destination
paths, keyframe tile overrides, film grain references and legacy inter headers. Both
dav1d and libaom must decode all frames without reporting bitstream errors.

For an optional GPU check, run `python tests/check_sanitizer.py path/to/av1gpu-video`
with NVIDIA Compute Sanitizer installed. Racecheck, Synccheck, Memcheck and Initcheck
must produce identical streams for each of two three-frame clips. The 72×56 clip
covers a single superblock row. The 144×80 clip spans three columns and two rows,
so one keyframe wavefront includes blocks from both rows. For this clip the test
also checks the CPU entropy run's decision grid for an intra block with neighbors
above, left and above-left, then compares each sanitized encode with that stream.

`tests/check_video.py` and `tests/check_pframes.py` compare every displayed sample with the
encoder's reconstruction using dav1d. `tests/check_inter.py` exercises the older inter modes.
The optional `check-motion` executable checks collisions, masked planes, boundaries, slot recycling
and order-hint wraparound. It also forces legal and unrepresentable vector differences,
checks edge fallback on all three planes and compares the parallel implicit-motion pass with
a single-block raster walk across tile and superblock boundaries. `tests/check_export.py` covers file conversion, frame rates, audio and
output protection. `tests/check_quality.py` covers decoder agreement, irregular dimensions, mixed
prediction settings, determinism, level tags and optional comparisons against the earlier
encoder. Near-lossless random noise exercises the output capacity of uneven tiles on all
three entropy paths. The 1.1 comparison sets the old sRGB transfer tag explicitly and
normalizes the five sequence level bits before checking every remaining byte.
The motion test also checks maximum coefficient payloads for all 19 transform sizes and
both plane types. `check-dependency` exercises 11 geometry and horizon combinations, key allocation, delta-Q
continuity, run-to-run repeatability, cached analysis, forecast arithmetic and short-shot limits.

The last line on standard error is a JSON record. `wall_ms` and `fps` measure the encoder
process from its internal timer. `gpu_ms_scope` marks the historical `gpu_ms` field as the sum
of keyframe timers. Submission, filter waits and the writer overlap, so their individual host
times cannot be added to estimate throughput. `--pframes` also reports the preset, number of
keyframes, scene cuts and video payload size and rate. The benchmark uses an external timer
from process launch to exit for both encoders.

The video encoder is built with CMake. For a different CUDA GPU, compile
for that architecture and rerun the decoder tests. The current converter targets progressive
SDR and constant-rate output. HDR, higher bit depths, 4:4:4 output and preserving variable input
timestamps require further work.
