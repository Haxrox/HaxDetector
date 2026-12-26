from haxdetector.models import (
    MotionPriority,
    ObjectDetection,
    VlmClassification,
    effective_event_priority,
    priority_for_label,
)


def _det(label: str, confidence: float) -> ObjectDetection:
    return ObjectDetection(1.0, label, confidence, 0, 0, 10, 10, 100, 100)


def test_priority_for_label_maps_all_tiers_case_insensitively():
    assert priority_for_label("PERSON") == MotionPriority.PERSON
    assert priority_for_label(" Car ") == MotionPriority.VEHICLE
    assert priority_for_label("raccoon") == MotionPriority.WILDLIFE
    assert priority_for_label("Coyote") == MotionPriority.WILDLIFE
    assert priority_for_label("BEAR") == MotionPriority.WILDLIFE
    assert priority_for_label("animal") == MotionPriority.WILDLIFE
    assert priority_for_label("package") == MotionPriority.PACKAGE
    assert priority_for_label("Cat") == MotionPriority.PET
    assert priority_for_label("dog") == MotionPriority.PET
    assert priority_for_label("PET") == MotionPriority.PET
    assert priority_for_label("bird") == MotionPriority.OTHER
    assert priority_for_label("unknown_thing") == MotionPriority.OTHER
    assert priority_for_label(None) == MotionPriority.OTHER
    assert priority_for_label("foliage_wind") == MotionPriority.NOISE


def test_priority_tie_breaking_prefers_priority_then_confidence():
    detections = [_det("car", 0.95), _det("person", 0.55)]
    best = min(detections, key=lambda d: (priority_for_label(d.label), -d.confidence))
    assert best.label == "person"

    wildlife_vs_pet = [_det("dog", 0.95), _det("coyote", 0.40), _det("bear", 0.60)]
    best_animal = min(
        wildlife_vs_pet, key=lambda d: (priority_for_label(d.label), -d.confidence)
    )
    assert best_animal.label == "bear"

    same_tier = [_det("car", 0.60), _det("truck", 0.85)]
    best_vehicle = min(
        same_tier, key=lambda d: (priority_for_label(d.label), -d.confidence)
    )
    assert best_vehicle.label == "truck"


def test_effective_event_priority_vlm_overrides_and_fallbacks():
    # VLM wildlife overrides YOLO dog mislabel
    assert (
        effective_event_priority(
            [_det("dog", 0.85)],
            VlmClassification(True, "wildlife", "Coyote in yard."),
        )
        == MotionPriority.WILDLIFE
    )
    # VLM pet overrides YOLO bear mislabel
    assert (
        effective_event_priority(
            [_det("bear", 0.70)],
            VlmClassification(False, "pet", "Neighbor dog."),
        )
        == MotionPriority.PET
    )
    # VLM other/unverified or None fall back to detections
    assert (
        effective_event_priority(
            [_det("car", 0.80)],
            VlmClassification(False, "unverified", "Unavailable."),
        )
        == MotionPriority.VEHICLE
    )
    assert (
        effective_event_priority(
            [_det("person", 0.60)],
            VlmClassification(False, "other", "Motion."),
        )
        == MotionPriority.PERSON
    )
    assert (
        effective_event_priority([_det("cat", 0.90)], None) == MotionPriority.PET
    )
    assert effective_event_priority([], None) == MotionPriority.OTHER


def test_min_mention_priority_gates_pings():
    min_mention = MotionPriority.WILDLIFE
    assert MotionPriority.PERSON <= min_mention
    assert MotionPriority.VEHICLE <= min_mention
    assert MotionPriority.WILDLIFE <= min_mention
    assert not (MotionPriority.PACKAGE <= min_mention)
    assert not (MotionPriority.PET <= min_mention)
    assert not (MotionPriority.OTHER <= min_mention)
    assert not (MotionPriority.NOISE <= min_mention)
