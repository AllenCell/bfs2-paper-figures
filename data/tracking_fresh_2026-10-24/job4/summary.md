# Job 4: ~1 Tvox/frame masks-only, track_ooc=True (16 GB slab budget), dff9f7f9d fix(tracking): write label masks past 4 GiB as BigTIFF, and , GPU 0

## tvox_ref_ooc
- frame [192, 1257, 1257] = 0.30 Gvox, tiles [1, 1, 1], objects/frame 300-304, fg 0.105, file 0.00 GB/frame, written in 4 s
- status ok; guard wall 12.1 s, peak tree RSS 3.13 GB, min available 195.1 GB, GPU peak 817.0 MiB (idle 383.0)
- track 6.7 s, CTC export 3.0 s, peak RSS 3.28 GB, min available 195.7 GB, tracks 308, per tile {'tracks': 308.0, 'parent_links': 8.0}

## tvox_ooc
- frame [6336, 12570, 12570] = 1001.12 Gvox, tiles [33, 10, 10], objects/frame 990000-1003200, fg 0.105, file 8.53 GB/frame, written in 6860 s
- status ok; guard wall 22609.4 s, peak tree RSS 43.36 GB, min available 154.6 GB, GPU peak 1956.0 MiB (idle 383.0)
- track 14423.7 s, CTC export 8135.2 s, peak RSS 43.37 GB, min available 154.7 GB, tracks 1016400, per tile {'tracks': 308.0, 'parent_links': 8.0}

Per-tile invariance (1 Tvox vs the single zoom-3 tile): YES ({'tracks': 308.0, 'parent_links': 8.0} vs {'tracks': 308.0, 'parent_links': 8.0})
