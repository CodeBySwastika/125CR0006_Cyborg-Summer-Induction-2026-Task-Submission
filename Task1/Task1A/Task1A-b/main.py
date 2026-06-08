#!/usr/bin/env python3

import os
from script import analyze_video

# ==========================================
# VIDEO PATH  (direct full path — no joining needed)
# ==========================================

video_path = "/home/swastika/Documents/VS CODE/Cyborg task/Cyborg-Summer-Induction-2026/Task1/Task1A/Task1A-b/Test_videos/arena_video_2.mp4"

# ==========================================
# RUN STUDENT SCRIPT
# ==========================================

result = analyze_video(video_path)

# ==========================================
# DISPLAY OUTPUT
# ==========================================

print("\n========== DETECTED OUTPUT ==========\n")

print(f"top_wall_hits    : {result['top_wall_hits']}")
print(f"bottom_wall_hits : {result['bottom_wall_hits']}")
print(f"left_wall_hits   : {result['left_wall_hits']}")
print(f"right_wall_hits  : {result['right_wall_hits']}")

print("\n=====================================\n")