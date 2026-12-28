# ColorVideoVDP configuration files

This directory contains configuration files and look-up tables used by ColorVideoVDP.

Editing those files in the installation directory is not recommended. Instead, create a separate directory or file with the new configuration and then pass `--config-paths <your_directory_or_file>` when invoking `cvvdp` from the command line. You can also set an environment variable `CVVDP_PATH` with such a directory. When searching for the configuration files, ColorVideoVDP will check the directories in the following order: 
* The directory passed as `--config-paths <your_directory_or_file>`
* The directory pointed by `CVVDP_PATH`
* The installation directory (`pycvvdp/vvdp_data`)

You can specify more than one path (separated by a space). If the path is a file, its name must start with the name of the config file and have the same extension, for example `display_models_custom.json`. If the path is a directory, it must contain the config file with the same name as those in `pycvvdp/vvdp_data`. 

## cvvdp_parameters.json

This file contains the parameters from ColorVideoVDP calibration. 

## display_models.json

Contains a list of available display models. Each display models specifies:
* Display geometry: its dimensions and resolution
* Display photometric characteristic: its peak luminance, black level, reflectivity
* Input color space and EOTF: name listed in color_spaces.json. Each colorspace specifies its primaries and an EOTF used to transform display-encoded values into linear color.

Each entry contains the following fields:

* `name` - descriptive name
* `resolution` [res_x, res_y] - display resolution in pixels
* `pixels_per_degree` (optional) - specify the visual resolution in pixels per degree. If present, the viewing distance and display size are ignored. You still need to provide the `resolution`.
* `colorspace` - the name of a color space, listed in color_spaces.json - see below. The default is `sRGB`.
* `viewing_distance_meters` or `viewing_distance_inches` - viewing distance in meters or inches
* `diagonal_size_inches` or `diagonal_size_meters` - the size of the display diagonal in inches or meters
* `fov_diagonal` (alternative to the diagonal size) - the diagonal field of view in degrees (e.g. for VR headsets)
* `full_screen_resize` (optional) - resize both test and reference content to the full resolution of the display, using one of the methods: `bilinear`, `bicubic`, `nearest` or `area`. This has the same effect as the `--full-screen-resize` command line option (it works with videos, images and image sequences). The aspect ratio of the video is preserved: if it differs from that of the display, either the width or the height is reduced to fit within the display and a warning is shown. If the option is passed on the command line, it takes precedence over this field; pass `--full-screen-resize none` to disable the resizing set in the display model. By default, the content is not resized.
* `max_luminance` - the maximum (peak) luminance in cd/m^2 (or nit)
* `contrast` - contrast. For 1000:1 contrast, put there 1000. The default is 500.
* `min_luminance` (alternative to `contrast`) - the black level of the display in cd/m^2
* `E_ambient` - the amount of ambient light in lux. The default is 0.
* `k_refl` - reflectivity of the screen, assuming a matte screen. The default is 0.005 (which is 0.5%).
* `exposure` - the content in a linear colour space is multiplied by the exposure value. The default is 1. This can be used in combination with various HDR file formats, which often lack information about the absolute luminance levels. 
* `source` - comment, typically URL to the source from which the information comes from

## color_spaces.json

List of available color spaces and their EOTFs. 

Each entry contains the following fields:

* `EOTF` - Non-linearity used to transform display-encoded pixel values (in the input) to linear values - absolute or relative. Select from `sRGB`, `PQ`, `HLG`, `linear` or a string with numerical value (e.g. 2.2) for gamma. 
* `whitepoint` - currently unused
* `RGB2X`, `RGB2Y`, `RGB2Z` - three vectors with a 3x3 matrix converting from the native source/display color space to CIE XYZ 1931
* `XYZ2R`, `XYZ2G`, `XYZ2B` - unused

The selected color space specifies color space of the input image/video and the color space of the display. It is currently not possible to have input pixels in different color space than the one used by the display. 
