import pandas as pd

from patch2meta.demo.build import candidate_patches, lookup_table, url_key


def test_url_key_ignores_host_locale_query_and_slash():
    a = url_key("https://www.leagueoflegends.com/en-us/news/game-updates/patch-14-2-notes/")
    b = url_key("https://na.leagueoflegends.com/en-gb/news/game-updates/Patch-14-2-Notes?utm=x#top")
    assert a == b == "patch-14-2-notes"


def test_lookup_maps_skipped_riot_patches_and_keeps_original_riot_patch():
    pm = pd.DataFrame(
        {
            "patch": ["26.21", "26.22", "26.23"],
            "client_version": ["16.21", "16.22", "16.23"],
            "riot_url": [f"https://x/league-of-legends-patch-26-{n}-notes/" for n in (21, 22, 23)],
            "riot_patches_since_prev": [None, "26.21;26.22", None],
            "kept": [False, True, False],
        }
    )
    pro = pm[pm.kept]
    t = lookup_table(pm, pro)
    assert t["26.21"] == ["26.22", "26.21"]
    assert t["16.21"] == ["26.22", "26.21"]
    assert t["league-of-legends-patch-26-21-notes"] == ["26.22", "26.21"]
    assert t["26.22"] == ["26.22", "26.22"]
    assert "26.23" not in t  # no pro patch covers it yet


def test_candidate_patches_includes_prospective_unkept_forecasts():
    pm = pd.DataFrame(
        {
            "patch": ["26.20", "26.21", "26.22", "26.23"],
            "prev_patch": ["26.18", None, "26.20", None],
            "client_version": ["16.20", "16.21", "16.22", "16.23"],
            "riot_url": [f"https://x/patch-26-{n}-notes/" for n in (20, 21, 22, 23)],
            "riot_patches_since_prev": ["26.20", None, "26.21;26.22", None],
            "kept": [True, False, True, False],
            "split": ["test", "none", "none", "none"],
            "release_date": ["2026-10-07", "2026-10-21", "2026-11-04", "2026-11-18"],
            "n_pro_games": [531, 25, 158, 0],
        }
    )
    pro = candidate_patches(pm, {"26.22", "26.23"})
    assert list(pro.patch) == ["26.20", "26.22", "26.23"]
    row_23 = pro[pro.patch == "26.23"].iloc[0]
    assert row_23.prev_patch == "26.22"
    assert row_23.riot_patches_since_prev == "26.23"
    t = lookup_table(pm, pro)
    assert t["26.23"] == ["26.23", "26.23"]
