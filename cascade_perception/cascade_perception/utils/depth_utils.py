
import numpy as np
import pyrealsense2 as rs


def camera_info_to_intrinsics(msg):
    """Convert ROS CameraInfo into RealSense intrinsics."""

    intr = rs.intrinsics()

    intr.width = msg.width
    intr.height = msg.height

    intr.fx = float(msg.k[0])
    intr.fy = float(msg.k[4])
    intr.ppx = float(msg.k[2])
    intr.ppy = float(msg.k[5])

    models = {
        'plumb_bob':
            rs.distortion.brown_conrady,

        'realsense_inverse_brown_conrady':
            rs.distortion.inverse_brown_conrady,

        'realsense_brown_conrady':
            rs.distortion.brown_conrady,
    }

    if msg.distortion_model not in models:
        raise ValueError(
            f'Unsupported distortion model: '
            f'{msg.distortion_model}'
        )

    if len(msg.d) != 5:
        raise ValueError(
            'Expected five distortion coefficients'
        )

    if not np.isfinite(
        [intr.fx, intr.fy, intr.ppx, intr.ppy, *msg.d]
    ).all():
        raise ValueError('Non-finite camera intrinsics')

    if intr.fx <= 0 or intr.fy <= 0:
        raise ValueError('Invalid camera intrinsics')

    intr.model = models[msg.distortion_model]
    intr.coeffs = [float(x) for x in msg.d]

    return intr


def sample_depth(
    depth_image,
    u,
    v,
    radius=2,
    min_depth=0.25,
    max_depth=2.0,
    min_samples=5,
    max_spread=0.04
):
    """Estimate robust depth around a landmark pixel."""

    height, width = depth_image.shape

    if not np.isfinite([u, v]).all():
        return None

    if not (0 <= u < width and 0 <= v < height):
        return None

    u = int(u)
    v = int(v)

    # Extract local depth neighbourhood.
    x1 = max(0, u - radius)
    x2 = min(width, u + radius + 1)

    y1 = max(0, v - radius)
    y2 = min(height, v + radius + 1)

    patch = depth_image[y1:y2, x1:x2]

    # Remove missing and out-of-range measurements.
    valid = patch[
        np.isfinite(patch)
        & (patch >= min_depth)
        & (patch <= max_depth)
    ]

    if valid.size < min_samples:
        return None

    # Reject patches containing different depth surfaces.
    spread = (
        np.percentile(valid, 90)
        - np.percentile(valid, 10)
    )

    if spread > max_spread:
        return None

    return float(np.median(valid))


def deproject_landmark(
    landmark,
    depth_image,
    intrinsics,
    **depth_params
):
    """Convert a MediaPipe landmark into metric XYZ."""

    height, width = depth_image.shape

    # Normalized MediaPipe coordinates to image pixels.
    u = landmark.x * width
    v = landmark.y * height

    if not np.isfinite([u, v]).all():
        return None

    if not (0 <= u < width and 0 <= v < height):
        return None

    depth = sample_depth(
        depth_image,
        u,
        v,
        **depth_params
    )

    if depth is None:
        return None

    # Native RealSense distortion-aware deprojection.
    point = rs.rs2_deproject_pixel_to_point(
        intrinsics,
        [float(u), float(v)],
        depth
    )

    point = np.asarray(point, dtype=np.float64)

    if not np.isfinite(point).all():
        return None

    return point
