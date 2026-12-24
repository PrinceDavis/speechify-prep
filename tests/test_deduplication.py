from pipeline.deduplication import ClipRegistry, SelectedClip


def test_register_distinguishes_source_identity_from_audio_identity(clip_record_factory):
    registry = ClipRegistry()
    first = clip_record_factory("a")
    second = clip_record_factory("b", digest="other")
    assert registry.register(first, 0) == SelectedClip(replaced=None)
    assert registry.register(first, 1) == "duplicate_id"
    assert registry.register(second, 2) == SelectedClip(replaced=None)
    assert registry.winning_clips() == [first, second]
    assert list(registry.duplicate_rejections()) == []


def test_late_winner_determines_transcript_conflicts(clip_record_factory):
    registry = ClipRegistry()
    early = clip_record_factory("b", episode="early", text="different")
    later = clip_record_factory("c", episode="later", text="hello")
    winner = clip_record_factory("a", episode="winner", text="hello")
    registry.register(early, 0)
    assert registry.register(later, 1) == "keep_existing"
    assert registry.register(winner, 2) == SelectedClip(replaced=early)
    assert registry.winning_clips() == [winner]
    assert list(registry.duplicate_rejections()) == [
        {"episode": "early", "cue": 0, "reasons": ["conflicting_text"], "detail": None},
        {"episode": "later", "cue": 1, "reasons": ["duplicate_audio"], "detail": None},
    ]
