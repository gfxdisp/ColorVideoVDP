# ColorVideoVDP: A visible difference predictor for color images and videos

[Web page](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/) | [Paper](https://doi.org/10.1145/3658144)

![ColorVideoVDP logo](imgs/cvvdp_logo_256.png) ![ColorVideoVDP graphical abstract](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/2024_cvvdp_graph_abstract_larger.gif)  [![](https://www.replicabilitystamp.org/logo/Reproducibility-small.png)](http://www.replicabilitystamp.org#https-github-com-gfxdisp-colorvideovdp)

ColorVideoVDP is a full-reference visual quality metric that predicts the perceptual difference between pairs of images or videos. Similar to popular metrics like PSNR, SSIM, and DeltaE 2000 it is aimed at comparing a ground truth reference against a distorted (e.g. blurry, noisy, color-shifted) version. 

This metric is unique because it is the first color-aware metric that accounts for spatial and temporal aspects of vision. 

The main features:
* models chromatic and achromatic contrast sensitivity using a novel contrast sensitivity model ([castleCSF](http://dx.doi.org/10.1167/jov.24.4.5)), allowing us to predict distortions in color and luminance;
* models spatio-temporal sensitivity so that it can predict visibility of artifacts like waveguide nonuniformity and other temporally varying artifacts;
* works with colorimetrically calibrated content, both SDR and HDR (any color space);
* can predict a single number quality correlate, a distortion map or a visualization of an error over time and visual channels (distogram). 

ColorVideoVDP is implemented in PyTorch and can be run efficiently on a CUDA-enabled GPU. It can also run on a CPU, but the processing times will be much longer, especially for video. Its usage is described [below](#example-usage).

The metric is explained in detail in:

> ColorVideoVDP: A visual difference predictor for image, video and display distortions.\
> Rafał K. Mantiuk, Param Hanji, Maliha Ashraf, Yuta Asano, Alexandre Chapiro.\
> In SIGGRAPH 2024 Technical Papers, Article 129\
> https://doi.org/10.1145/3658144

If you use the metric in your research, please cite the paper above. 

# Other metrics: ColorVideoVDP-ML, PU-PSNR

The repository also contains code for other metrics, which can be activated by passing `--metric` argument. Those metrics include: 

* ColorVideoVDP-tm - as shown in [this project](https://kenchen10.github.io/projects/tmometric/index.html), ColorVideoVDP performs well as a tone-mapping evaluation metric, outperforming dedicated tone mapping metrics, such as TMQI, FSITM and FFTMI. The change that improved the performance on tone mapping has been incorporated into ColorVideoVDP v0.6.0 so there is no need to change to another metric. See also [HDR content](#hdr-content).

* `pu-psnr-rgb2020` and `pu-psnr-y` - this metric transforms high dynamic range content into [PU21](https://github.com/gfxdisp/pu21), perceptually uniform space, and then computes PSNR, either on BT.2020 RGB color values, or luminance. It is a simple metric intended for HDR content. 

* `cvvdp-ml-saliency`, `cvvdp-ml-transformer` - the combination of ColorVideoVDP backbone with a machine-learning component, as explained [here](https://www.cl.cam.ac.uk/research/rainbow/projects/cvvdp-ml/). Those metrics performed very well in the [ICME](https://sites.google.com/view/icme25-vqm-gc/home?authuser=0) and [QoMEX](https://sites.google.com/view/qomex26-vqm-gc/home) video metric challenges and can be a great choice for the specific applications. However, at the moment they may not generalise as well as the regular ColorVideoVDP.

More details can be found in [metrics.md](/metrics.md).

## PyTorch quickstart
1. Start by installing [anaconda](https://docs.anaconda.com/anaconda/install/index.html) or [miniconda](https://docs.conda.io/en/latest/miniconda.html). Then, create a new environment for ColorVideoVDP and activate it:
```bash
conda create -n cvvdp python=3.14
conda activate cvvdp
```

2. Install [ffmpeg](https://ffmpeg.org/) and [FreeImage](https://freeimage.sourceforge.io/). The easiest option is to install using conda,
```bash
conda install ffmpeg conda-forge::freeimage
```

3. Install PyTorch by following [these instructions](https://pytorch.org/get-started/locally/) (OS-specific). **If you have an Nvidia GPU with appropriate drivers, it is recommended to install with conda for proper CUDA support**. To use MPS on a Mac, please install torch>=2.1.0. You may also want to install CUDA toolkit via conda:

```bash
conda install nvidia::cuda-toolkit
```

4a. Install from sources

Obtain the ColorVideoVDP codebase, by cloning the repository:
```bash
git clone git@github.com:gfxdisp/ColorVideoVDP.git   # skip if a .zip is provided or you use Github GUI
```

Install ColorVideoVDP with PyPI:
```bash
cd ColorVideoVDP
pip install -e .
```
*Note:* The "-e/--editable" option to `pip` is optional and should be used only if you intend to change the ColorVideoVDP code.

4b. Alternatively, you can install ColorVideoVDP from a PIP package:
```bash
pip install cvvdp
```
or, on systems with CUDA support
```bash
pip install cvvdp[cuda]
```

*Note:* If you skip the steps 1-4 and directly install from the pip package, ColorVideoVDP may still work, but will not use CUDA acceleration, and may be missing ffmpeg or FreeImage libraries. 


After installation, run `cvvdp` directly from the command line:

```bash
cvvdp --test test_file --ref ref_file --display standard_fhd
```
The test and reference files can be images or videos. The option `--display` specifies a display on which the content is viewed. See [vvdp_data/display_models.json](pycvvdp/vvdp_data/display_models.json) for the available displays.

See [Command line interface](#command-line-interface) for further details. ColorVideoVDP can be also run directly from Python - see [Low-level Python interface](#low-level-python-interface). 

## Examples

Compare all `ferris-test-*.mp4` files with the same reference `ferris-ref.mp4` using a custom display model, store results in a CSV file `res.csv`:
```bash
cvvdp --test example_media/structure/ferris-test-*.mp4 --ref example_media/structure/ferris-ref.mp4 --config-paths=display_models_custom.json --display my_display --result res.csv
```
where the custom display is described in a JSON file `display_models_custom.json`:
```json
{
  "my_display": {
    "name": "30-inch 4K monitor, peak luminance 200 cd/m^2, viewed under office light levels (250 lux), seen from 2 x display height", 
    "resolution": [1920, 1080], 
    "viewing_distance_meters":  1.0,  
    "diagonal_size_inches": 22,   
    "max_luminance": 500,   
    "contrast": 3000,
    "E_ambient": 100,
    "k_refl": 0.01,
    "source": "none" } 
}
```
Note that the file name must be `display_models_*.json`. The format of this file is explained [here](pycvvdp/vvdp_data/README.md).

Compare two 30 fps video files stored as PNG frames:
```bash
cvvdp --test test_frame_%05d.png --ref reference_frame_%05d.png --display standard_4k --fps 30
```

The same as above, but use only frames 10, 12, 14, ... Use Matlab's range notation to select frames.
```bash
cvvdp --test test_frame_%05d.png --ref reference_frame_%05d.png --display standard_4k --fps 30 --frames 10:2:
```

`--frames` works also with video files (including `.yuv`), but not with `--temp-resample`. Frames are numbered from 0 and the last frame is included. For example, compare frames 10, 12, ..., 50 of two videos:
```bash
cvvdp --test test.mp4 --ref reference.mp4 --display standard_fhd --frames 10:2:50
```
`--nframes` limits the number of the selected frames further.

Compare two HDR video files. Note that a display model with the right EOTF must be used.
```bash
cvvdp --test test_hdr_video.mp4 --ref reference_hdr_video.mp4 --display standard_hdr_pq
```

Check [examples](examples/) folder showing how to call ColorVideoVDP from Python or [matlab](matlab/) folder showing how to run a Matlab wrapper.

**Table of contents**
- [Display specification](#display-specification)
    - [Custom specification](#custom-display-specification)
- [HDR content](#hdr-content)
- [Yuv files](#yuv-files)
- [Reporting metric results](#reporting-metric-results)
- [Predicting quality scores](#predicted-quality-scores)
- [Usage](#example-usage)
    - [Command line interface](#command-line-interface)
    - [Visualization](#visualization)
    - [Configuration files](#configuration-files)
    - [Display model preview](#display-model-preview)
    - [Spatial and temporal padding](#spatial-and-temporal-padding)
    - [Interactive mode](#interactive-mode)
    - [Python interface](#python-interface)
    - [Loss function](#loss-function)
    - [Matlab interface](#matlab-interface)
- [How to report issues?](#how-to-report-issues)
- [Pull requests](#pull-requests)
- [Release notes](#release-notes)

## Display specification

Unlike most image quality metrics, ColorVideoVDP needs physical specification of the display (e.g., its size, resolution, peak brightness) and viewing conditions (viewing distance, ambient light) to compute accurate predictions. The specifications of the displays are stored in [vvdp_data/display_models.json](pycvvdp/vvdp_data/display_models.json). You can add the exact specification of your display to this file, or create a new JSON file and pass the directory it is located in as `--config-paths` parameter (see [Configuration files](#configuration-files)). If the display specification is unknown to you, you are encouraged to use one of the standard display specifications listed on the top of that file, for example `standard_4k`, or `standard_fhd`. If you use one of the standard displays, there is a better chance that your results will be comparable with other studies. 

You specify the display by passing `--display` argument to `cvvdp`. Run with `--display ?` to get a list of available display models. 

Note that the specification in `display_models.json` is for the display and not the image. If you select to use `standard_4k` with the resolution of 3840x2160 for your display and pass a 1920x1080 image, the metric will assume that the image occupies one quarter of that display (the central portion). If the image resolution happens to be larger than the display resolution, it will *not* be cropped and instead ColorVideoVDP will assume a larger display. If you want to enlarge (or shrink) the image to the full resolution of the display, pass `--full-screen-resize {bilinear,bicubic,nearest,area}` option (it works with videos, images and image sequences). The aspect ratio of the video is preserved: if it differs from that of the display, the video is resized to fit within the display (its width or height is smaller than the display resolution) and a warning is shown. The same can be set for a display with the `"full_screen_resize"` field in `display_models.json`; the command line option takes precedence (`--full-screen-resize none` disables the resizing set in the display model). 

The display model also determines the colour space and transfer function (EOTF) used for the input content. For example, when the input is an HDR video encoded using PQ EOTF,  you need to pass -d standard_hdr_pq. See [HDR content](#hdr-content) for more information. 

You can use this [online calculator](https://www.cl.cam.ac.uk/research/rainbow/projects/display_calc/) to check or compute display geometric parameters. 

### Custom display specification

If you run the metric from the command line, we recommend that you create a directory with a copy of `display_models.json`, add a new display specification in that file and then add to the command line `--config-paths <path-to-dir-with-json-file> --display <name-of-display-spec>`. The format of `display_models.json` is explained [here](pycvvdp/vvdp_data/README.md).

If you run the metric from Python code, the display photometry and geometry can be specified by passing `display_name` parameter to the metric. Alternatively, if you need more flexibility in specifying display geometry (size, viewing distance) and its colorimetry, you can instead pass objects of the classes `vvdp_display_geometry`, `vvdp_display_photo_eotf` (for both SDR and HDR displays). You can also create your own subclasses of those classes for custom display specification. 

## HDR content

(Python command line only) You can use the metric to compare: 

* HDR video files encoded using PQ (SMPTE ST 2084) or HLG EOTF functions. Pass the video files as `--test` and `--ref` arguments and specify `--display standard_hdr_pq` or `--display standard_hdr_hlg`.

* OpenEXR images. The images *MUST* contain absolute linear color values (color graded values, emitted from the display). That is, if the display peak luminance is 1000, RGB=(1000,1000,1000) corresponds to the maximum value emitted from the display. If you pass images with the maximum value of 1, the metric will assume that the images are very dark (the peak of 1 nit) and result in incorrect predictions. You need to specify `--display standard_hdr_linear` to use correct EOTF. 

* You can also use ColorVideoVDP to evaluate tone mapping. You need to pass two displays models:
```bash
cvvdp --test example_media/nancy_church_reinhard02.png --ref example_media/nancy_church.hdr -d standard_4k standard_hdr_linear
```
Note that `nancy_church.hdr` image must be scaled in the absolute units (e.g., cd/m^2).


**Troubleshooting on Linux:** You may need to update your library path by adding the following line to your `~/.bashrc`:
```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/conda/miniconda3/lib
```

## YUV files

ColorVideoVDP can natively (without ffmpeg) read .yuv RAW video files if their filename contains all metadata. For example, a file

```
ferris-bicubic-bicubic_1280x720p25_420_8bit_sdr.yuv
```

will be read assuming 1280 px width and 720 px height, 25 frames per second, 420 chroma subsampling, 8 bits per colour channel, and BT709 (SDR) colour space. 

The file name should contain the following fields, separated by an underscore '_': 
* resolution as `<width>x<height>`
* frame rate as `<frames per second>fps` or specified after the resolution `<width>x<height>p<frames per second>`
* chroma subsampling as `<chroma mode>p`, `<chroma mode>i`, or `<chroma mode>`, where `<chroma mode>` is `420`, `422` or `444`. 
* bit depth as `<bitdepth>bit` or `<bitdepth>b`, where `<bitdepth>` is either 8 or 10.

Other recognized keywords are: `2020`, `709`, `pq2020`, `hdr`, `sdr`, `pq`, `hlg`. 

The colour space specification (709, 2020 etc.) is currently ignored. Instead, the colour space must be explicitly specified in the [display specification](#display-specification) by selecting a display model from the [configuration files](pycvvdp/vvdp_data/README.md).

Both test and reference files must be YUV; RAW files cannot be mixed with regular video files in MP4 or other containers. 

Add `--verbose` to check whether the metadata was correctly decoded. It is also worth running with `--metric dm-preview` to check that the files are correctly decoded. 

## Chroma upsampling

4:2:0 and 4:2:2 video (both regular video files and .yuv files) is upsampled to 4:4:4 with bilinear interpolation by default. Pass `--chroma-upsampling {bilinear,bicubic,lanczos3}` to select another filter (e.g. `lanczos3` for a sharper reconstruction). 

The filter phases follow the location of the 4:2:0 chroma samples, given as `chroma_420_sample_loc_type` (H.273 / ISO/IEC 23091-2 Subclause 8.7, values 0-5). By default (`--chroma-420-sample-loc-type auto`), the type is taken from the video stream (`chroma_location` in ffprobe); when the stream does not specify it, and for .yuv files, the H.264/HEVC default 0 is assumed (chroma horizontally co-sited with the even luma columns, vertically halfway between rows). Pass `--chroma-420-sample-loc-type 1` for JPEG/MPEG-1 style (centred) content, or any type from 0 to 5. There is no 4:2:2 equivalent: 4:2:2 chroma is always treated as co-sited with the even luma columns (BT.601/709/2020). Both options are ignored with `--ffmpeg-cc`. Versions before 0.5.8 used bilinear upsampling with centred chroma, which shifted the chroma of type-0 content by half a pixel; pass `--chroma-420-sample-loc-type 1` to reproduce that behaviour for 4:2:0 video. 

## Reporting metric results

When reporting the results of the metric, please include the string returned by the metric, such as:
`"ColorVideoVDP v0.6.0, 75.4 [pix/deg], Lpeak=200, Lblack=0.2, Lrefl=0.3979 [cd/m^2], (standard_4k)"`
This is to ensure that you provide enough details to reproduce your results. 

## Predicted quality scores

ColorVideoVDP reports image/video quality in the JOD (Just-Objectionable-Difference) units. The highest quality (no difference) is reported as 10 and lower values are reported for distorted content. In case of very strong distortion, or when comparing two unrelated images, the quality value can drop below 0. 

The main advantage of JODs is that they (a) should be linearly related to the perceived magnitude of the distortion and (b) the difference of JODs can be interpreted as the preference prediction across the population. For example, if method A produces a video with the quality score of 8 JOD and method B gives the quality score of 9 JOD, it means that 75% of the population will choose method B over A. The plots below show the mapping from the difference between two conditions in JOD units to the probability of selecting the condition with the higher JOD score (black numbers on the left) and the percentage increase in preference (blue numbers on the right).

<table>
  <tr>
    <td>Fine JOD scale</td>
    <td>Coarse JOD scale</td>
  </tr>
  <tr>
    <td><img width="512" src="imgs/fine_jod_scale.png"></img></td>
    <td><img width="512" src="imgs/coarse_jod_scale.png"></img></td>
  </tr>
</table>

# Example usage

## Command line interface
The main script to run the model on a set of images or videos is [run_cvvdp.py](pycvvdp/run_cvvdp.py), from which the binary `cvvdp` is created. Run `cvvdp --help` for detailed usage information.

For the first example, we will compare the performance of ColorVideoVDP to the popular Delta E 2000 color metric. A video was degraded with 3 different color artifacts using ffmpeg:
1. Gaussian noise: `ffmpeg ... -vf noise=alls=28.55:allf=t+u ...`
1. Increased saturation: `ffmpeg ... -vf eq=saturation=2.418 ...`
1. Colorbalance: `ffmpeg ... -vf colorbalance=rm=0.3:gm=0.3:bm=0.3:rs=0.15:gs=0.2:bs=0.2`

The magnitude of each degradation was adjusted so that the predicted maximum **Delta E 2000 = 33.5**. As Delta E 2000 is not sensitive to spatial or temporal components of the content, it is unable to distinguish between these cases.

To predict quality with ColorVideoVDP (shown below), run:

```bash
cvvdp --test example_media/structure/ferris-test-*.mp4 --ref example_media/structure/ferris-ref.mp4 --display standard_fhd --heatmap supra-threshold --distogram
```

|Original | ![ferris wheel](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/heatmaps/ferris-ref.gif) | Quality | Heatmaps |
| :---: | :---: | :---: | :---: |
| Gaussian noise | ![noise](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/heatmaps/ferris-noise.gif) | DE00 = 33.5  <br /> CVVDP = 8.89 | ![noise-heatmap](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/heatmaps/ferris-test-noise_heatmap.gif) |
| Saturation | ![saturation](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/heatmaps/ferris-sat.gif) | DE00 = 33.5 <br /> CVVDP = 6.59 | ![sat-heatmap](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/heatmaps/ferris-test-sat_heatmap.gif) |
| Colorbalance | ![wb](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/heatmaps/ferris-wb.gif) | DE00 = 33.5 <br /> CVVDP = 5.68 | ![wb-heatmap](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/reports/heatmaps/ferris-test-wb_heatmap.gif) |

## Visualization

In addition to the single-valued quality score in the JOD units, ColorVideoVDP can generate a heatmap (video or image) and a distogram. The heatmap is generated when `--heatmap` command argument is passed with one of the following options:
* `supra-threshold` - the difference values between 0 and 3 will be mapped to blue to yellow colors (visualizes large differences)
* `threshold` - the difference values between 0 and 1 will be mapped to green to red colors (visualizes small differences)
* `raw` - the difference values between 0 and 10 will be mapped to 0-1 range (black to white).

The `--distogram` command line argument can be followed by a floating point value. If present, it will be used as the maximum JOD degradation to use in the visualization. If omitted, the largest difference in any channel, band and frame is used.

The `--dump-channels` arguments outputs intermediate stages of the ColorVideoVDP processing pipeline. Jump to timestamp 27:02 in [this Webinar](https://doi.org/10.52843/cassyni.89170n) for an explanation what the exported videos represent. The available options are `temporal`, `lpyr`, and `difference`.

All visualization files will be saved in the current directory and the filename will contain the name of the test image/video. To change the directory in which those files are saved, pass `--output-dir` option. 

## Configuration files

Configuration files contain a list of available display models (`display_models.json`), color spaces (`color_spaces.json`) and the parameters of the metric (`cvvdp_parameters.json`). Those are located by default in `pycvvdp/vvdp_data` folder. Different locations could be specified with the `--config-paths` argument or the `CVVDP_PATH` environment variable. 

The `"colorspace"` field of a display model can be set to `"auto"`. The color space is then detected for each test and reference file: for videos, from the metadata (`color_transfer`, `color_primaries` and `color_space`, as reported by `ffprobe`), which selects one of `BT.709`, `BT.2020`, `BT.601-525`, `BT.601-625`, `Display P3 Apple`, `BT.2020-PQ` or `BT.2020-HLG`; for OpenEXR (`.exr`) and Radiance (`.hdr`) images it is `BT.709-linear`, and for other image formats `sRGB`. If the color space of a video file cannot be detected (e.g., a video without color metadata), `cvvdp` shows an error and exits with a non-zero code. Content without any metadata (`.yuv` and `.mat` files, arrays passed to `cvvdp.predict()`) is assumed to be `sRGB`. The display models without a `"colorspace"` field use `sRGB`. The color space of the display model can be overridden with `--source-colorspace`, e.g. `--source-colorspace BT.709` for a video without color metadata (pass two names for different test and reference color spaces). In Python, use `display_photometry.with_colorspace('sRGB')`.

If you want to use a different color space or display model, make a copy of the corresponding file in another directory, add your custom entry, and then pass the path to either the directory or the file as the `--config-paths` argument.

You can also use a different metric calibration file by passing a path to another `cvvdp_parameters.json` file. 

The modified configuration files must start with the same name as the original file (excluding the file name extension). For example, you can create a new metric parameter file `cvvdp_parameters_new.json`, but `new_cvvdp_parameters.json` will not be recognized. 

When looking for the configuration files, the paths specified in the `--config-paths` will be checked first, followed by the directory pointed by the environment variable `CVVDP_PATH`, followed by the default directory `pycvvdp/vvdp_data`. 

To check which `display_models.json` file is used, run `cvvdp` with `--display ?`. 

To check which `cvvdp_parameters.json` file is used, run `cvvdp` with `--verbose`.

## Display model preview

To preview the images/video that are sent to the metric (after applying a display model), pass `--metric dm-preview`. It will write OpenEXR images or HDR videos (`<base-name>-test.[exr|mp4]`, `<base-name>-reference.[exr|mp4]`) with the output of the display model. Those will be stored in the current directory or one specified with `--output-dir`. The files will contain absolute colour values, for example, `RGB=[100 100 100]` means D65 white at 100 nit luminance. 

This functionality is useful if you suspect that video/images are incorrectly loaded or the display model is incorrectly used. You can use a scientific image viewer, such as pfsview from [pfstools](https://pfstools.sourceforge.net/), to preview the frames.

You can also use alternative versions of this debug "metric":
* `--metric dm-preview-exr` - when processing video, OpenEXR frames will be written instead of a video file. 
* `--metric dm-preview-sbs` - instead of creating two separate files, one for reference and one for test, put those in the same frame side-by-side (test on the left or top, reference on the right or bottom). 
* `--metric dm-preview-exr-sbs` - the two above combined

## Spatial and temporal padding

ColorVideoVDP sometimes needs to access pixels outside the frame, or frames before the first frame. This is required for the causal temporal filters that operate on a 250 ms window, and the Laplacian filters used for spatial decomposition. The padding options specify how those missing pixels should be generated. 

You set **temporal padding** by passing `--temp-padding` argument to the `cvvdp` command line, or setting `temp_padding` argument of the `cvvdp` class constructor. The available options are:
* `replicate` - repeat the first frame.
* `symmetric` - a mirror-like reflection; if the first frame has index 0, frame -1 has index 1 and so on. If the video sequence is shorter than what is required by the temporal filter, the video sequence will be repeated in a ping-pong manner. This padding better preserves the dynamic of the video and is used by default from version 0.6.0.

You set **spatial padding** by passing `--spatial-padding` argument to the `cvvdp` command line, or setting `spatial_padding` argument of the `cvvdp` class constructor. The available options are:
* `zero` - pixels outside the frame are assumed to have zero values.
* `symmetric` - a mirror-like reflection (default).
* `valid` - the subbands are shrunk to contain only the pixels for which the spatial filter can be computed. 

The `symmetric` padding is best at preserving image and motion statistics, but it comes with a consequence: the distortion that is near the frame edge (or the beginning of the video) will be duplicated and, therefore, count twice when computing quality. 

The metric has been calibrated for the default values of the padding parameters. Changing padding will change the predictions and may result in a slightly less accurate metric performance. 

## Interactive mode

`cvvdp` will need to initialize PyTorch every time it starts, which will lead to a significant slow down when evaluating many files. To avoid this slowdown, you can start `cvvdp` in interactive mode by passing `--interactive` argument. When started that way, each line on the standard input should contain a complete list of arguments, as you would pass them to `cvvdp` program (but without the `cvvdp`). For example: 
```bash
> cvvdp --interactive
--test example_media/aliasing/ferris-bicubic-bicubic.mp4 --ref example_media/aliasing/ferris-ref.mp4 --display "standard_fhd"
--test example_media/aliasing/ferris-bicubic-nearest.mp4 --ref example_media/aliasing/ferris-ref.mp4 --display "standard_fhd"
```
You can obviously prepare a text file with those arguments and pass that file with the shell redirection `<`. The example above can be also run using wildcards:
```bash
cvvdp --test example_media/aliasing/ferris-*-*.mp4 --ref example_media/aliasing/ferris-ref.mp4 --display "standard_fhd"
```

## Python interface
ColorVideoVDP can also be run through the Python interface by instantiating the `pycvvdp.cvvdp` class.

```python
import pycvvdp

I_ref = pycvvdp.load_image_as_array(...)
I_test = pycvvdp.load_image_as_array(...)

cvvdp = pycvvdp.cvvdp(display_name='standard_4k', heatmap='threshold')
JOD, m_stats = cvvdp.predict( I_test, I_ref, dim_order="HWC" )
```

Below, we show an example comparing ColorVideoVDP to the popular SSIM metric. While SSIM is aware of the structure of the content, it operates on luminance only, and is unable to accurately represent the degradation of a color-based artifact like chroma subsampling.

![chroma_ss](imgs/chroma_ss.png)

More examples can be found in these [example scripts](examples).

## Loss function

ColorVideoVDP can be used as a differentiable loss function in PyTorch. Use `cvvdp.loss` function for that. Examples of how to use ColorVideoVDP as a loss can be found in [examples/ex_adaptive_chroma_subsampling.py](examples/ex_adaptive_chroma_subsampling.py) and [examples/ex_image_reconstruction.py](examples/ex_image_reconstruction.py).

A few caveats:
* Similarly as many perceptual losses, ColorVideoVDP may disrupt the convexity of the loss landscape making the convergence slower or impossible.
* Because of that, it is advisable that ColorVideoVDP is used in combination with well-behaved losses, such as L1 or L2.
* Alternatively, ColorVideoVDP can be used at the latter training stage after the L1 or L2 solution has almost converged. 
* The optimization will work much better on lower-dimensional problems in which only a few parameters are optimized. 

## Matlab interface

There is no native implementation of ColorVideoVDP in Matlab, but you can use a wrapper that can be found in the [matlab](matlab/) directory.

# How to report issues?

Please use "Issues" tab in GitHub. 

When reporting a problem, run `cvvdp` with `--verbose` argument and paste the entire output of the terminal, including the command line used to run `cvvdp`. If possible, include images/video on which the problem can be reproduced. 

# Pull requests

If you found a way to improve ColorVideoVDP, submit your pull request. To ensure that your pull request is swiftly accepted:

* Make the pull request using as the base the latest development branch (`dev_<version>`) rather than the `main` branch.

* Run `python -m tests.test_all` (from the repository root) before and after introducing your changes and compare the results. 

# The family of VDP metrics

We have released a series of VDP metrics, each with different features and strengths:

| Metric | Predicts | Features | Prog. language |
|--------|----------|----------|----------------|
| [HDR-VDP](https://github.com/gfxdisp/hdrvdp) | Image quality, visibility, contrast distortions | Glare, aging | Matlab |
| [FovVideoVDP](https://github.com/gfxdisp/FovVideoVDP) | Image/Video quality | Foveated and non-foveated viewing | Matlab, Python (PyTorch) |
| [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) | Image/Video quality, tone mapping quality | Colour (chromatic CSF) | Python (PyTorch), [C++/Halide](https://github.com/gfxdisp/ColorVideoVDP-halide), Matlab wrapper |

Each of the above metrics works on both standard- and high-dynamic-range content (SDR/HDR). ColorVideoVDP is the latest metric. It is also the fastest, especially the Halide version. HDR-VDP is the most feature-rich but it is also the slowest and not recommended for video. 

# Release notes

* v0.6.0 (?)
  - ColorVideoVDP v0.6.0 introduced a small change that has greatly improved metric performance when evaluating the results of tone mapping and also improved stability when ColorVideoVDP is used for optimization. Prior to v0.6.0, ColorVideoVDP used the reference image to find the background luminance for contrast sensitivity. From v0.6.0 onwards, the sensitivity is computed separately for the test and reference images. 
  - ColorVideoVDP 0.6.0 has been retrained on 5 datasets: [XR-DAVID](https://doi.org/10.17863/CAM.108210), [UPIQ](https://doi.org/10.17863/CAM.68372), [KADID10k](https://database.mmsp-kn.de/kadid-10k-database.html), the dataset from QoMEX 2026 Challenge [Video Quality Assessment for Asymmetric Encoded Videos](https://sites.google.com/view/qomex26-vqm-gc/home) and the HDR display quality dataset from the [What is HDR?](https://doi.org/10.1145/3721238.3730629) paper.
  - `heatmap_file` passed to the `cvvdp.predict` allows to save heatmaps to video files (of infinite length) rather than store them in memory
  - Display photometry can now be specified separately for the test and reference content. This is useful when evaluating tone mapping, e.g., comparing a tone-mapped sRGB image to HDR reference
  - The original ColorVideoVDP can be still run by passing `--metric cvvdp-0-5-8`
  - New examples: `ex_luminance_masking.py`, `ex_contrast_masking.py`, `ex_custom_video_source.py`, `ex_noise_concealment.py`
  - The inference and backpropagation is up to 40% faster thanks to various code optimisations (thanks to Ethan Chen)

* v0.5.8 (12/December/2026)
  - Multiple bug fixes: bug in symmetric padding of the Laplacian pyramid; corrected colour scaling of the distogram; and multiple fixes for the corner cases found with Claude.
  - Improved performance: memory copy is now reduced and video frames are pre-fetched in a separate thread for faster loading (1.2-2x speed-up)

* v0.5.7 (2/August/2026)
  - Bug fix: `--temp-padding=symmetric` now works with very short video files
  - `--temp-padding=replicate` is used as the default

* v0.5.6 (4/June/2026)
  - added `--debug` and `--count-frames`
  - various bug fixes
  - progress bar shown when video is processed
  - added support for `--temp-padding=symmetric`
  - added support for 422 chroma subsampling
  - fixed support for YUV files
  - various fixes to --device=mps (on Apple Silicon), now MPS is selected by default
  - a new testing framework in `tests` to ensure new changes do not break anything

* v0.5.5 (31/October/2025)
  - Fixed distograms
  - `--temp-resample` accepts an optional parameter - the maximum frame rate to use for temporal resampling

* v0.5.4 (24/September/2025)
  - Fixed memory leak

* v0.5.3 (22/September/2025)
  - Added: ColorVideoVDP can now process batches of images or video (in a PyTorch tensor)
  - Bug fix: small discrepancy in the predictions depending on how many frames are processed at once (gpu memory)

* v0.5.1 (20/June/2025)
  - Released as a PIP package.

* v0.5.0 (20/June/2025)
  - Added two new metrics: `cvvdp-ml-saliency` and `cvvdp-ml-transformer`. See [metrics.md](./metrics.md) for more info. 
  - Fixed heat map visualization when the test image has very small dynamic range (thanks to Yuta).

* v0.4.3 (30/May/2025)
  - Fixed: Base bands were incorrectly weighted when generating heat maps. 
  - Fixed: Improved Matlab interface - handles negative JODs and video heatmaps (thanks to CaptainS5)
  - Now can handle videos that do not contain the number of frames in the meta-data
  - Added `--temp-resample` option that allows to compare videos of different frame rates

* v0.4.2 (29/September/2024)
  - Added: Support for HLG EOTF (e.g. iPhone HDR video) - thanks to Cosmin Stejerean
  - Added: `--dump-channels` for generating videos with intermediate processing stages (debugging and visualization)
  - Added: Processing of videos stored as image frames, described using the C-notation `frame_%04d.png`. New arguments: '--fps' and '--frames'
  - Fixed: A better memory model for estimating how many frames can be processed at once on a GPU. Added '--gpu-mem' argument.
  - Added: 'exposure' field in a display model JSON file

* v0.4.1 (27/April/2024) 
  - Added `loss` function to cvvdp and examples showing how to use it in `examples/ex_adaptive_chroma_subsampling.py` and `ex_image_reconstruction.py`.
  - Added `--metric dm-preview` for previewing or debugging of the display model

* v0.4.0 (19/January/2024) 
  - An improved masking model and supra-threshold contrast coding
  - A new calibration with a small improvement in performance
  - Matlab wrapper

* v0.3.0 (04/Sep/2023) - First public release

* v0.1.0 - Initial internal release.

The detailed list of changes can be found in [ChangeLog.md](ChangeLog.md).
