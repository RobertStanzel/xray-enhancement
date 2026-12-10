# Dataset

A small set of chest X-ray images used to test the enhancement pipeline. All of
them come from Wikimedia Commons and are freely licensed (public domain or
CC BY), so they can be redistributed with attribution.

They were downloaded and converted to small grayscale PNGs with
[`fetch_dataset.py`](fetch_dataset.py); `manifest.csv` has the same information
in machine-readable form.

| File | Source | License | Author |
|------|--------|---------|--------|
| `input/normal_01.png` | [ChestNL.jpg](https://commons.wikimedia.org/wiki/File:ChestNL.jpg) | Public domain | KieranMaher (English Wikibooks) |
| `input/normal_02.png` | [Chest Xray 1.png](https://commons.wikimedia.org/wiki/File:Chest_Xray_1.png) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0) | Nishanpatel86 |
| `input/normal_03.png` | [Human chest x-ray, adult male, with central venous catheter.jpg](https://commons.wikimedia.org/wiki/File:Human_chest_x-ray,_adult_male,_with_central_venous_catheter.jpg) | Public domain | medical image, not copyrightable in country of origin (Poland) |

## Notes

- The images were resized so the longer side is at most 512 px and converted to
  grayscale. The content is otherwise unchanged.
- `normal_02.png` is CC BY 4.0, so if you reuse it you must credit the author
  (Nishanpatel86) and link the license. The other two are public domain.
- Source of everything: [Wikimedia Commons](https://commons.wikimedia.org).
