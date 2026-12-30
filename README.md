# Realistic weather icons

15 realistic weather icons with a transparent background, one for each weather condition of Home Assistant.

![All icons](overview.png)

- `png/704`: 704 x 600 pixels
- `png/176`: 176 x 150 pixels
- `images.h`: all icons as C++ arrays for small displays (256 colours each, with transparency)
- `source`: the program that builds the icons (`python3 build.py`, needs numpy, scipy and Pillow)

| File | Home Assistant condition |
|---|---|
| `clear_night` | clear-night |
| `cloudy` | cloudy |
| `exceptional` | exceptional |
| `fog` | fog |
| `hail` | hail |
| `lightning` | lightning |
| `lightning_rainy` | lightning-rainy |
| `partlycloudy_sun` | partlycloudy, by day |
| `partlycloudy_moon` | partlycloudy, at night |
| `pouring` | pouring |
| `rainy` | rainy |
| `snowy` | snowy |
| `snowy_rainy` | snowy-rainy |
| `sunny` | sunny |
| `windy` | windy, windy-variant |

## How they were made

The cloud was made with an AI image generator (Google). The sun, moon, rain, snow, hail, lightning, wind, fog and warning
sign are computed by the program in `source`, which was written with an AI assistant (Claude).

## Licence

As far as any rights in these icons and the program exist, Urs P. Küderli waives them under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). You can use, change and share them for any purpose, also
commercially, without permission and without credit. They come without any warranty.
