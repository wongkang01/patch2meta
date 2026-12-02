import pandas as pd

from patch2meta.demo.build import lookup_table, url_key


def test_url_key_ignores_host_locale_query_and_slash():
    a = url_key("https://www.leagueoflegends.com/en-us/news/game-updates/patch-14-2-notes/")
    b = url_key("https://na.leagueoflegends.com/en-gb/news/game-updates/Patch-14-2-Notes?utm=x#top")
    assert a == b == "patch-14-2-notes"


def test_lookup_maps_skipped_riot_patches_to_their_pro_patch():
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
    assert t["26.21"] == t["26.22"] == t["16.21"] == "26.22"
    assert t["league-of-legends-patch-26-21-notes"] == "26.22"
    assert "26.23" not in t  # no pro patch covers it yet
