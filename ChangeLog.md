# v0.6.0 (?)
* Added: The contrast sensitivity is computed separately for test and reference images. This much improves the predictions of display quality and for tone mapping. See Sec. 3.3 in [this paper](http://dx.doi.org/10.1145/3799902.3811107).
* Added: Display photometry can now be specified separately for the test and reference content. This is useful when evaluating tone mapping, e.g., comparing a tone-mapped sRGB image to HDR reference.
* Added: `heatmap_file` passed to the `cvvdp.predict` allows to save heatmaps to video files (of infinite length) rather than store them in memory
* Added: new examples - `ex_luminance_masking.py`, `ex_contrast_masking.py`, `ex_custom_video_source.py`, `ex_noise_concealment.py`
* Fixed: Updated the peak frequency of each band using a more accurate estimate
* Fixed: Code optimizations that reduce the inference and backpropagation times (up to 43% on a CUDA device) - thanks to Ethan Chen
* Fixed: the number of pyramid levels is set to stop at 0.2 cpd (excluding the base band)
* Fixed: with `old_band_peaks` (used by `cvvdp-0-5-8`), the number of pyramid bands is the same as in v0.5.8, so that `cvvdp-0-5-8` gives the same results as v0.5.8
* Added: added spatial padding options
* Fixed: new rule for the number of frames processed at once on a GPU: blocks are no larger than needed to fully utilize the GPU, no tensor exceeds 2 GiB (which caused incorrect results on GPUs with very large memory, e.g., AMD MI355X), video decoding runs in parallel with the processing of a block, and the metric retries with smaller blocks when it runs out of GPU memory. Added `--block-frames` argument.
* `lpyr_min_freq` (the lowest frequency band of the pyramid) is read from `cvvdp_parameters.json` (default 0.2 cpd).
* Added: `"colorspace": "auto"` in `display_models.json` detects the color space of each video from its metadata (`sRGB` for images, `BT.709-linear` for OpenEXR/HDR images); an error is shown if it cannot be detected for a video file; `.yuv`/`.mat` files and arrays are assumed to be `sRGB`. Added `BT.2020`, `BT.601-525` and `BT.601-625` color spaces and fixed the `XYZ2*` matrices of `Display P3 Apple`. `cvvdp` now exits with a non-zero code on errors. 
* Added `--source-colorspace` to override the colour space of the display model.

# v0.5.9 (?)
* Fixed: 4:2:0 and 4:2:2 chroma is upsampled according to the chroma sample location. For 4:2:0, `--chroma-420-sample-loc-type` (H.273 Chroma420SampleLocType, 0-5) is taken from the stream, 0 by default; 4:2:2 chroma is always co-sited with the even luma columns. Previously, chroma was assumed to be centred, which shifted the chroma of H.264/HEVC (type 0) content by half a pixel.
* Added: `--chroma-upsampling {bilinear,bicubic,lanczos3}` selects the filter used to upsample 4:2:0 and 4:2:2 chroma. The default is `bilinear`, as in the previous versions.
* Added: `"full_screen_resize"` field in `display_models.json` (the `full_screen_resize` attribute of `vvdp_display_geometry`), which works as `--full-screen-resize`. The command line option takes precedence; `--full-screen-resize none` disables the resizing set in the display model.
* Changed: full-screen resize (`--full-screen-resize`, `"full_screen_resize"`) preserves the aspect ratio of the video: if it differs from that of the display, the width or height is reduced to fit within the display and a warning is shown. `video_source_yuv_file` now preserves the aspect ratio by default (`retain_aspect_ratio=True`). This changes the predictions for videos whose aspect ratio differs from that of the display.
* Added: full-screen resize (`--full-screen-resize`, `"full_screen_resize"`) now works also with images and image sequences (it used to report "not implemented").
* Fixed: `cvvdp` exits with a non-zero code (1) when an error is reported (e.g. a missing file or test and reference images of different resolutions), so that scripts can detect it. In the interactive mode, it continues with the next line.
* Added: `--frames first:step:last` works also with video files (the frames are selected with an ffmpeg filter, for both the default and `--ffmpeg-cc` readers) and `.yuv` files (`video_reader_yuv`). It cannot be combined with `--temp-resample`.
* Added: `--temp-padding valid` (`temp_padding='valid'` in `cvvdp`): no temporal padding. The first frames (the temporal filter length - 1, e.g. 8 frames at 25 fps) only initialise the temporal filter; the quality, heatmap and distogram are computed for the remaining frames. Not supported by the `cvvdp_ml` metrics.
* Fixed: `--count-frames` with `.yuv` files resulted in an invalid (negative) number of frames.

# v0.5.8 (19/12/2026)
* Fixed: bug in the symmetric padding of the Laplacian pyramid
* Fixed: distogram now uses the same colour range for each channel
* Fixed: the context image in heatmap is tone-mapped per-frame rather than a block of frames (otherwise the results depend on the block size)
* Added: pre-fetching when loading video - the metric and video decoding runs in parallel (up to 2x speed-up)
* Fixed: reduced the amount of memory-copy (substantial speed-up)
* Fixed: error reported when test and reference video frame do not match in resolution
* Fixed: Claude fixed multiple typos and inconsistencies in the code and the documentation
* Fixed: several minor bugs fixed in Claude code review
* Fixed: a few minor security gaps fixed by claude
* Fixed: reading `.mat` files (used by the Matlab wrapper) failed with NumPy 2.5 or newer ("only 0-dimensional arrays can be converted to Python scalars")
* Added: `--version` argument

# v0.5.7 (2/08/2026)
* Fixed: `--temp-padding=symmetric` now works with very short videos (when the number of frames in the stream is smaller than the temporal filter length)
* Change: `--temp-padding` is set to `replicate` by default for compatibility with the previous versions

# v0.5.6 (4/06/2026)
* Fixed: incorrect assert in dm_preview_metric.py
* Fixed: disabled some unnecessary warning messages when dm-preview was selected
* Fixed: YCbCr to RGB transform changed from BT.601 to BT.709 (issue #36)
* Fixed: `--dump-channels` works again (was broken after adding the batch mode)
* Fixed: `--device=mps` works again (on Apple Silicon)
* Added: Progress bar
* Added: `--debug` will display the full stack trace when error is encountered. Otherwise, the stack trace should be hidden.
* Added: `--count-frames` will use slow but accurate method to ensure that we know the exact number of frames in the stream.
* Added: `--temp-padding=symmetric` is now implemented.
* Fixed: reduced frame delay with `--temp-resample`
* Fixed: support for reading Yuv files
* Added: 422 chroma subsampling is now natively supported
* Added: new display models in the `display_models.json`
* Fixed: pu_psnr_y was compared linear instead of PU21 values (thanks to jgerster0)
* Added: MPS selected instead of CPU as default (on Apple Silicon)
* Added: A new testing framework in `tests` to ensure new changes do not break anything

# v0.5.5 (31/10/2025)
* Bug fix: Distogram export works again (it was broken after introducing the batch mode)
* Fixed: A more meaningful message when a metric does not generate a distogram or heatmap but it is asked to generate such
* Fixed: --temp-resample accepts an optional parameter - the maximum frame rate to use for temporal resampling

# v0.5.4 (24/09/2025)
* Bug fix: Caching was causing a huge mem-leak

# v0.5.3 (22/09/2025)
* Added: Batch mode for faster processing
* Bug fix: small discrepancy in the predictions depending on how many frames are processed at once (gpu memory) (thanks to Yancheng)
* Removed dependency on the deprecated pynvml package
* Minor changes to avoid warnings in Python 3.13

# v0.5.1 (20/06/2025)
* Fixed missing files in the PIP release

# v0.5.0 (20/06/2025)
* Added two new metrics: cvvdp-ml-saliency and cvvdp-ml-transformer. See [metrics.md](./metrics.md) for more info. 
* Fixed: Heat map visualization when the test image has very small dynamic range (thanks to Yuta).
* Fixed: More accurate color transform is used when dumping channels (thanks to Simon)
* Added documentation for `--dump-channels`.

# v0.4.3 (30/05/2025)
* Interpolation of the CSF is a bit faster now (thanks to Dongyeon)
* Fixed: Updated broken `calibration/*.py` scripts. Now they use `--config-paths` instead of discontinued `--config-dir`.
* Fixed: Base bands were incorrectly weighted when generating heat maps. 
* Fixed: Improved Matlab interface - handles negative JODs and video heatmaps (thanks to CaptainS5)
* Now can handle videos that do not contain the number of frames in the meta-data
* Added `--temp-resample` option that allows to compare videos of different frame rates
* Fixed: The default device is now 'cuda' instead of 'cuda:0' (thanks to soCzech)

# v0.4.2 (29/09/2024)
* Files are now sorted after the wildcard expansion
* Updated PU21 encoding parameters so that they are in sync with those in https://github.com/gfxdisp/pu21/
* Added: `--dump-channels` for generating videos with intermediate processing stages (debugging and visualization)
* Added: Support for HLG EOTF (e.g. iPhone HDR video) - thanks to Cosmin Stejerean
* Added: Processing of videos stored as image frames, described using the C-notation `frame_%04d.png`. New arguments: '--fps' and '--frames'
* Fixed: A better memory model for estimating how many frames can be processed at once on a GPU. Added '--gpu-mem' argument.
* Added: 'exposure' field in a display model JSON file.
* Added: `--result` argument to store results in a CSV file.
* Fixed: Added examples to README.md and improved documentation.
* Added: ColorVideoVDP logo.

# v0.4.1 (27/04/2024)
* Added `--metric dm-preview` for debugging of the display model
* Added a `loss` method to cvvdp and `examples/ex_adaptive_chroma_subsampling.py`
* Added "pixels_per_degree" as an optional field in `display_models.json`
* Platform is printed when running with `--verbose` (for reporting bugs/issues)

# v0.4 (19/01/2024)
* A new calibration with a small improvement in performance
* Improved predictions for supra-threshold contrast across color directions
* Improved masking model
* Added Matlab wrapper
* CLI now has --interactive mode to process multiple images/video without restarting PyTorch
* Fixed distogram generation for images
* "--quiet" flag now ensures that no warning messages end up in the stdout
* CSF updated to the latest castleCSF fit
* added 'luminance' color space to handle luminance-only data

# v0.3 (05/09/2023)
* Added value range checks when the metric is running on HDR data (to avoid passing relative values)
* Added SSIM as an alternative metric
* Better handling of paths to configuration files

# v0.2
* Updated ColorVideoVDP model with cross-channel masking and more advanced pooling, different calibration and better prediction accuracy.
* Added distograms
* Changed handling of paths to configuration files

# v0.1.1 
* Heatmaps are now saved using ffmpeg's mpeg4 codec for better compatibility across platforms
* Fixed freezing on Windows when reading long videos (due to bug in python's /dev/null implementation)
* Added plain psnr_rgb metric, which operates on display-encoded values (or PU21-encoded if needed)
* Updated PU-PSNR-* to use 100 nit as the peak + to computed PSNR for all pixels in the video (rather than mean PSNR over all frames).
* Reorganized display_models.json - now color space is a part of the display model json spec, EOTF is a part of color space json spec.

# v0.1.0 Initial beta release (27 March 2023)