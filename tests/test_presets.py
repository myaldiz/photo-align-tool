"""All shipped presets load and are internally consistent."""
from passport_photo.presets import list_presets, load_all, load_preset


def test_all_presets_load():
    names = list_presets()
    assert {"turkey_passport", "us_passport_visa", "schengen_visa", "icao_9303"} <= set(names)
    presets = load_all()
    assert len(presets) == len(names)


def test_preset_ranges_sane():
    for name, p in load_all().items():
        hh = p.head_height_mm
        assert hh.min <= hh.target <= hh.max, name
        va = p.vertical_anchor.mm
        assert va.min <= va.target <= va.max, name
        assert p.width_mm > 0 and p.height_mm > 0, name
        assert p.vertical_anchor.mode in ("crown_top_margin", "eye_from_bottom"), name
        # head must fit inside the photo height
        assert hh.max < p.height_mm, name


def test_px_size_exact():
    p = load_preset("turkey_passport")
    # 50x60 mm @ 300 dpi -> 590 x 709 px
    assert p.px_size(300) == (round(50 / 25.4 * 300), round(60 / 25.4 * 300))
