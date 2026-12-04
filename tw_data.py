"""Taiwan release, translation, and servant form data."""

import json
from functools import lru_cache
from pathlib import Path


def apply_mapping_patch(base, patch):
    for key, value in patch.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            apply_mapping_patch(base[key], value)
        else:
            base[key] = value


@lru_cache(maxsize=1)
def load_tw_mappings():
    directory = Path("chaldea-data/dist")
    mapping = {}
    for path in sorted(directory.glob("mappingData.*.json")):
        apply_mapping_patch(mapping, json.loads(path.read_text(encoding="utf-8")))
    patch = directory / "mappingPatch.json"
    if patch.exists():
        apply_mapping_patch(mapping, json.loads(patch.read_text(encoding="utf-8")))
    return mapping


def tw_mapping(key):
    return load_tw_mappings().get(key, {})


def tw_released_ids():
    ids = tw_mapping("entity_release").get("TW")
    if not ids:
        print("[TW] 缺少實裝 ID 清單")
    return set(ids or [])


def tw_name(text, key):
    return tw_mapping(key).get(str(text), {}).get("TW") or f"{text}（缺台服譯名）"


def tw_trait_releases():
    return {
        int(trait_id): set(regions["TW"])
        for trait_id, regions in tw_mapping("svt_trait_release").items()
        if isinstance(regions.get("TW"), list)
    }


def active_trait_additions(servant, now):
    for addition in servant.get("traitAdd", []):
        if addition.get("eventId"):
            continue
        start = addition.get("startedAt")
        end = addition.get("endedAt")
        if start is None or end is None:
            print(f"[TW] 從者 {servant['id']} 追加特性 {addition['idx']} 缺少台服起訖時間")
            continue
        if start <= now and (end == 0 or now <= end):
            yield addition


def trait_addition_applies(addition, servant_id, limit, costume_key, costume_limit):
    if addition.get("limitCount", -1) not in (-1, limit, costume_key, costume_limit):
        return False
    condition = addition.get("condType", "none")
    if condition in ("none", 0):
        return True
    # Only an ascension form can certify this servant's minimum ascension.
    return (
        condition == "svtLimit"
        and addition.get("condId") == servant_id
        and isinstance(addition.get("condNum"), int)
        and limit is not None
        and limit >= addition["condNum"]
    )


def tw_servant_forms(jp, regional, now):
    """Use Atlas TW for form data and Chaldea for regional release allowlists."""
    releases = tw_trait_releases()
    collection = jp["collectionNo"]
    source = regional if regional is not None else jp
    ascension = source.get("ascensionAdd", {})
    photos = jp["extraAssets"]["faces"]
    costume_release = tw_mapping("costume_release").get("TW")
    costume_data = (regional.get("profile") or {}).get("costume", {}) if regional else {}
    jp_costumes = (jp.get("profile") or {}).get("costume", {})
    additions = list(active_trait_additions(regional, now)) if regional else []
    for addition in additions:
        condition = addition.get("condType", "none")
        if condition not in ("none", 0) and not (
            condition == "svtLimit" and addition.get("condId") == jp["id"]
            and isinstance(addition.get("condNum"), int)
        ):
            print(f"[TW] 從者 {jp['id']} 追加特性 {addition['idx']} 的解鎖條件無法由隊伍設定判定：{condition}")

    forms = {}

    def add_form(key, name, img, limit, costume_key=None, costume_limit=None):
        def form_override(field):
            entries = ascension.get(field, {})
            if limit is not None:
                return entries.get("ascension", {}).get(str(limit))
            costumes = entries.get("costume", {})
            return costumes.get(str(costume_key), costumes.get(str(costume_limit)))

        traits = {trait["id"] for trait in (form_override("individuality") or source["traits"])}
        attribute = form_override("attribute")
        if attribute:
            attributes = {"sky": 200, "earth": 201, "human": 202, "star": 203, "beast": 204}
            traits.difference_update(attributes.values())
            traits.add(attributes[attribute])
        for addition in additions:
            if trait_addition_applies(addition, jp["id"], limit, costume_key, costume_limit):
                traits.update(trait["id"] for trait in addition["trait"])
        traits = sorted(trait for trait in traits if trait not in releases or collection in releases[trait])
        cost = form_override("overwriteCost")
        forms[key] = {"name": name, "traits": traits, "img": img, "cost": source["cost"] if cost is None else cost}

    for limit in range(5):
        key = "default" if limit == 0 else f"asc{limit}"
        name = "默认" if limit == 0 else ("最終再臨" if limit == 4 else f"靈基再臨{limit}")
        photo = photos["ascension"].get(str(limit + 1), photos["ascension"].get("4"))
        add_form(key, name, photo, limit)
    for key, costume in costume_data.items():
        if costume.get("costumeCollectionNo", 0) <= 0:
            continue
        if costume_release is not None and int(key) not in costume_release:
            continue
        img = photos.get("costume", {}).get(key) or regional["extraAssets"]["faces"].get("costume", {}).get(key)
        if img:
            jp_costume = jp_costumes.get(key)
            name = tw_name(jp_costume["name"], "costume_names") if jp_costume else costume["name"]
            add_form(key, name, img, None, int(key), costume["id"])
    return forms
