import pyrealsense2 as rs
pipe = rs.pipeline()
cfg  = rs.config()
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipe.start(cfg)
intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
pipe.stop()

print("fx = ", intr.fx)
print("fy = ", intr.fy)
print("ppx = ", intr.ppx)
print("ppy = ", intr.ppy)
print("coeffs = ", intr.coeffs)
