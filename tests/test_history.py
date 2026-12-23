"""Tests for unified multi-step Undo/Redo across SQLite state and real disk files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from recording_classifier.cache import FeatureCache, RecordingRecord
from recording_classifier.history import HistoryStep, UndoManager
from recording_classifier.organize import apply_moves, sync_groups_on_disk


def test_unified_multistep_undo_redo_with_disk_sync(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    library = tmp_path / "library"
    staging.mkdir()
    db_path = tmp_path / "hist.db"

    f1 = staging / "t1.m4a"
    f2 = staging / "t2.m4a"
    f1.write_bytes(b"song1")
    f2.write_bytes(b"misc1")

    with FeatureCache(db_path) as cache:
        g_song = cache.create_group("vocal", name="Song A", category_id="vocal")
        g_misc = cache.get_or_create_misc_group()
        for p, h, gid in ((f1, "hh1", g_song.id), (f2, "hh2", g_misc.id)):
            cache.upsert(
                RecordingRecord(
                    path=str(p),
                    file_hash=h,
                    size_bytes=5,
                    mtime=1.0,
                    original_duration=10.0,
                    active_duration=9.0,
                    modality="vocal",
                    modality_score=50.0,
                    transcript="la",
                    normalized_lyrics="la",
                    chroma_events=np.zeros((0, 12), dtype=np.float32),
                    coarse_vec=np.zeros(300, dtype=np.float32),
                    updated_at=1.0,
                    group_id=gid,
                )
            )

    hist = UndoManager()

    # Step 1: Organize files into library/<category>/<group>/
    with FeatureCache(db_path) as cache:
        b1_g, b1_a = cache.snapshot_state()
    org_res = apply_moves(db_path, staging, target_dir=library, use_category_dirs=True)
    with FeatureCache(db_path) as cache:
        a1_g, a1_a = cache.snapshot_state()
    hist.push(
        HistoryStep(
            label="Organize",
            before_groups=b1_g,
            after_groups=a1_g,
            before_assignments=b1_a,
            after_assignments=a1_a,
            disk_moves=org_res["disk_moves"],
            created_dirs=org_res["created_dirs"],
        )
    )
    assert (library / "Vocal" / "Song A" / "t1.m4a").is_file()
    assert (library / "Miscellaneous" / "Miscellaneous" / "t2.m4a").is_file()

    # Step 2: Move t2.m4a from Miscellaneous into Song A and sync disk
    with FeatureCache(db_path) as cache:
        b2_g, b2_a = cache.snapshot_state()
        t2_cur = cache.find_by_hash("hh2").path
        cache.set_recording_group(t2_cur, g_song.id, source="manual")
    dm2, cd2 = sync_groups_on_disk(db_path, [g_song.id], library, use_category_dirs=True)
    with FeatureCache(db_path) as cache:
        a2_g, a2_a = cache.snapshot_state()
    hist.push(
        HistoryStep(
            label="Move t2",
            before_groups=b2_g,
            after_groups=a2_g,
            before_assignments=b2_a,
            after_assignments=a2_a,
            disk_moves=dm2,
            created_dirs=cd2,
        )
    )
    assert (library / "Vocal" / "Song A" / "t2.m4a").is_file()

    # Step 3: Rename Song A -> Song B and sync disk
    with FeatureCache(db_path) as cache:
        b3_g, b3_a = cache.snapshot_state()
        cache.rename_group(g_song.id, "Song B")
    dm3, cd3 = sync_groups_on_disk(db_path, [g_song.id], library, use_category_dirs=True)
    with FeatureCache(db_path) as cache:
        a3_g, a3_a = cache.snapshot_state()
    hist.push(
        HistoryStep(
            label="Rename Song B",
            before_groups=b3_g,
            after_groups=a3_g,
            before_assignments=b3_a,
            after_assignments=a3_a,
            disk_moves=dm3,
            created_dirs=cd3,
        )
    )
    assert (library / "Vocal" / "Song B" / "t1.m4a").is_file()
    assert (library / "Vocal" / "Song B" / "t2.m4a").is_file()

    # Undo Step 3: reverts rename on disk & DB while keeping Step 2 & Step 1 intact!
    assert hist.undo(db_path) == "Rename Song B"
    assert (library / "Vocal" / "Song A" / "t1.m4a").is_file()
    assert (library / "Vocal" / "Song A" / "t2.m4a").is_file()
    with FeatureCache(db_path) as cache:
        assert cache.get_group(g_song.id).name == "Song A"

    # Undo Step 2: returns ONLY t2.m4a to Miscellaneous; Step 1 stays organized!
    assert hist.undo(db_path) == "Move t2"
    assert (library / "Vocal" / "Song A" / "t1.m4a").is_file()
    assert (library / "Miscellaneous" / "Miscellaneous" / "t2.m4a").is_file()
    with FeatureCache(db_path) as cache:
        assert cache.find_by_hash("hh2").group_id == g_misc.id

    # Redo Step 2 & Step 3
    assert hist.redo(db_path) == "Move t2"
    assert (library / "Vocal" / "Song A" / "t2.m4a").is_file()
    assert hist.redo(db_path) == "Rename Song B"
    assert (library / "Vocal" / "Song B" / "t1.m4a").is_file()
    assert (library / "Vocal" / "Song B" / "t2.m4a").is_file()

    # Adobe-style timeline and direct jump across disk moves
    entries, cur = hist.timeline()
    assert len(entries) == 4
    assert entries[0]["is_initial"] is True
    assert cur == 3
    assert hist.jump_to(1, db_path) == "Organize"
    assert (library / "Vocal" / "Song A" / "t1.m4a").is_file()
    assert (library / "Miscellaneous" / "Miscellaneous" / "t2.m4a").is_file()
    entries2, cur2 = hist.timeline()
    assert cur2 == 1
    assert entries2[2]["is_future"] is True
    assert entries2[3]["is_future"] is True

    # Jump forward to Step 3 and verify max_steps trimming
    assert hist.jump_to(3, db_path) == "Rename Song B"
    assert (library / "Vocal" / "Song B" / "t2.m4a").is_file()
    hist.set_max_steps(2)
    entries3, cur3 = hist.timeline()
    assert cur3 == 2
    assert len(entries3) == 3
    assert entries3[1]["label"] == "Move t2"
    assert entries3[2]["label"] == "Rename Song B"


def test_persistent_history_reload_and_original_auto_paths(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    library = tmp_path / "library"
    staging.mkdir()
    db_path = tmp_path / "persist.db"

    f1 = staging / "rec1.m4a"
    f1.write_bytes(b"audio1")
    with FeatureCache(db_path) as cache:
        g1 = cache.create_group("vocal", name="Group One", category_id="vocal")
        g2 = cache.create_group("vocal", name="Group Two", category_id="vocal")
        cache.upsert(
            RecordingRecord(
                path=str(f1),
                file_hash="ph1",
                size_bytes=6,
                mtime=1.0,
                original_duration=8.0,
                active_duration=8.0,
                modality="vocal",
                modality_score=50.0,
                transcript="la",
                normalized_lyrics="la",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=g1.id,
            )
        )

    hist = UndoManager(max_steps=20, db_path=db_path)
    with FeatureCache(db_path) as cache:
        b1_g, b1_a = cache.snapshot_state()
    org_res = apply_moves(db_path, staging, target_dir=library, use_category_dirs=True)
    with FeatureCache(db_path) as cache:
        a1_g, a1_a = cache.snapshot_state()
        rec_after_org = cache.find_by_hash("ph1")
        assert rec_after_org.original_path == str(f1.resolve())
        assert rec_after_org.auto_classified_path == str(library / "Vocal" / "Group One" / "rec1.m4a")
    hist.push(
        HistoryStep(
            label="Organize",
            before_groups=b1_g,
            after_groups=a1_g,
            before_assignments=b1_a,
            after_assignments=a1_a,
            disk_moves=org_res["disk_moves"],
            created_dirs=org_res["created_dirs"],
        )
    )

    # Move rec1 manually into Group Two and sync on disk
    with FeatureCache(db_path) as cache:
        b2_g, b2_a = cache.snapshot_state()
        cur = cache.find_by_hash("ph1").path
        cache.set_recording_group(cur, g2.id, source="manual")
    dm2, cd2 = sync_groups_on_disk(db_path, [g2.id], library, use_category_dirs=True)
    with FeatureCache(db_path) as cache:
        a2_g, a2_a = cache.snapshot_state()
        rec_after_move = cache.find_by_hash("ph1")
        assert rec_after_move.path == str(library / "Vocal" / "Group Two" / "rec1.m4a")
        # Original & initial auto-classified paths remain preserved!
        assert rec_after_move.original_path == str(f1.resolve())
        assert rec_after_move.auto_classified_path == str(library / "Vocal" / "Group One" / "rec1.m4a")
    hist.push(
        HistoryStep(
            label="Move to Group Two",
            before_groups=b2_g,
            after_groups=a2_g,
            before_assignments=b2_a,
            after_assignments=a2_a,
            disk_moves=dm2,
            created_dirs=cd2,
        )
    )

    # Simulate restart / power loss: brand-new UndoManager reloads persisted timeline!
    reloaded = UndoManager(max_steps=20, db_path=db_path)
    entries, cur_idx = reloaded.timeline()
    assert len(entries) == 3
    assert cur_idx == 2
    assert reloaded.jump_to(0, db_path) == ""
    assert f1.is_file()
    assert reloaded.jump_to(2, db_path) == "Move to Group Two"
    assert (library / "Vocal" / "Group Two" / "rec1.m4a").is_file()


def test_manual_anchor_learning_and_original_location_skip(tmp_path: Path) -> None:
    from recording_classifier.cache import ORIGINAL_LOCATION_GROUP_ID
    from recording_classifier.config import VocalConfig
    from recording_classifier.organize import plan_moves
    from recording_classifier.pipeline import recluster_single_group, run_incremental_group

    db_path = tmp_path / "learn.db"
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()

    f_base = src_dir / "base.m4a"
    f_manual = src_dir / "rescued.m4a"
    f_new = src_dir / "incoming.m4a"
    f_orig = src_dir / "restored.m4a"
    for f in (f_base, f_manual, f_new, f_orig):
        f.write_bytes(b"x")

    with FeatureCache(db_path) as cache:
        grp = cache.create_group("vocal", name="Target Song", category_id="vocal")
        orig_grp = cache.get_or_create_original_location_group()
        # Base take has lyrics A; rescued manual anchor has totally distinct chorus lyrics B.
        cache.upsert(
            RecordingRecord(
                path=str(f_base),
                file_hash="lh1",
                size_bytes=1,
                mtime=1.0,
                original_duration=10.0,
                active_duration=10.0,
                modality="vocal",
                modality_score=50.0,
                transcript="alpha beta gamma delta epsilon",
                normalized_lyrics="alpha beta gamma delta epsilon",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=grp.id,
                assignment_source="auto",
            )
        )
        cache.upsert(
            RecordingRecord(
                path=str(f_manual),
                file_hash="lh2",
                size_bytes=1,
                mtime=1.0,
                original_duration=10.0,
                active_duration=10.0,
                modality="vocal",
                modality_score=50.0,
                transcript="silver lantern river shadow quiet",
                normalized_lyrics="silver lantern river shadow quiet",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=grp.id,
                assignment_source="manual",
            )
        )
        # New ungrouped take matches ONLY the manually rescued anchor lyrics B!
        cache.upsert(
            RecordingRecord(
                path=str(f_new),
                file_hash="lh3",
                size_bytes=1,
                mtime=1.0,
                original_duration=10.0,
                active_duration=10.0,
                modality="vocal",
                modality_score=50.0,
                transcript="silver lantern river shadow quiet",
                normalized_lyrics="silver lantern river shadow quiet",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=None,
                assignment_source="auto",
            )
        )
        # Files restored to Original Location must be skipped by plan_moves even with include_all_tracked=True
        f_orig2 = src_dir / "restored2.m4a"
        f_orig2.write_bytes(b"y")
        for idx, (fp, fh) in enumerate(((f_orig, "lh4"), (f_orig2, "lh5"))):
            cache.upsert(
                RecordingRecord(
                    path=str(fp),
                    file_hash=fh,
                    size_bytes=1,
                    mtime=1.0,
                    original_duration=10.0,
                    active_duration=10.0,
                    modality="vocal",
                    modality_score=50.0,
                    transcript="unrelated track words here together",
                    normalized_lyrics="unrelated track words here together",
                    chroma_events=np.zeros((0, 12), dtype=np.float32),
                    coarse_vec=np.zeros(300, dtype=np.float32),
                    updated_at=1.0,
                    group_id=orig_grp.id,
                    assignment_source="manual",
                )
            )

    # Incremental grouping matches f_new into grp via the manual anchor!
    run_incremental_group(db_path, out_path=None, vocal_cfg=VocalConfig(cluster_threshold=0.32))
    with FeatureCache(db_path) as cache:
        assert cache.find_by_hash("lh3").group_id == grp.id
        assert cache.find_by_hash("lh4").group_id == ORIGINAL_LOCATION_GROUP_ID

    plan = plan_moves(
        db_path,
        src_dir,
        target_dir=dst_dir,
        include_unclustered=True,
        use_category_dirs=True,
        include_all_tracked=True,
    )
    planned_srcs = {item.src_path for item in plan}
    assert f_orig.resolve() not in planned_srcs
    assert f_new.resolve() in planned_srcs

    # Re-clustering Original Location group works cleanly and removes it once empty
    recluster_single_group(db_path, ORIGINAL_LOCATION_GROUP_ID, out_path=None)
    with FeatureCache(db_path) as cache:
        assert cache.get_group(ORIGINAL_LOCATION_GROUP_ID) is None
