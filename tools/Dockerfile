
# =======================================================================================
# CASCADE - Collaborative Anticipatory Stacking with Collision-Aware Dynamic Execution
# Development Environment
#
# Ubuntu 22.04 | ROS 2 Humble | Python 3.10 | AMD64
# =======================================================================================

FROM ros:humble

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONUNBUFFERED=1

ARG USER_UID=1000
ARG USER_GID=1000
ARG HOME_DIR=/home/developer
ARG WS_NAME=cascade_ws
ARG BUILD_JOBS=4

USER root

# =======================================================================================
# 1. USER IDENTITY AND CORE SYSTEM PACKAGES
# =======================================================================================

RUN groupadd --gid ${USER_GID} developer || true

RUN useradd \
        --uid ${USER_UID} \
        --gid ${USER_GID} \
        --create-home \
        --shell /bin/bash \
        developer && \
    apt-get update && apt-get install -y \
        software-properties-common \
        build-essential \
        cmake \
        git \
        wget \
        curl \
        zip \
        unzip \
        sudo \
        nano \
        vim \
        net-tools \
        lsof \
        pulseaudio \
        iputils-ping \
        iproute2 \
        libpoco-dev \
        ca-certificates \
        pkg-config \
        gnupg \
        htop \
        tree \
        bash-completion \
    && echo 'developer ALL=(ALL) NOPASSWD:ALL' \
        > /etc/sudoers.d/developer \
    && chmod 0440 /etc/sudoers.d/developer \
    && rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 2. COMPILER AND PYTHON ENVIRONMENT
# =======================================================================================

RUN apt-get update && apt-get install -y \
        gcc-11 \
        g++-11 \
        python3-pip \
        python3-dev \
        python3-venv \
        python3-setuptools \
        python3-wheel \
        python3-tk \
        python3-colcon-common-extensions \
    && update-alternatives \
        --install /usr/bin/gcc gcc /usr/bin/gcc-11 100 \
        --slave /usr/bin/g++ g++ /usr/bin/g++-11 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 3. GRAPHICS, CAMERA AND MULTIMEDIA DEPENDENCIES
# =======================================================================================

RUN apt-get update && apt-get install -y \
        libglfw3 \
        libglfw3-dev \
        libgl1 \
        libgl1-mesa-dev \
        libgl1-mesa-glx \
        libgl1-mesa-dri \
        libglu1-mesa \
        libxinerama-dev \
        libxcursor-dev \
        libxrandr-dev \
        libxi-dev \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libxcb-xinerama0 \
        libqt5gui5 \
        libqt5widgets5 \
        libqt5core5a \
        libusb-1.0-0 \
        libusb-1.0-0-dev \
        libudev-dev \
        libportaudio2 \
        portaudio19-dev \
        ffmpeg \
        v4l-utils \
        ninja-build \
        zlib1g-dev \
        clang-12 \
        mesa-utils \
        x11-utils \
    && rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 4. SOURCE-BUILT ROBOTICS LIBRARIES
# =======================================================================================

RUN mkdir -p \
        ${HOME_DIR}/Libraries \
        ${HOME_DIR}/source_code

WORKDIR ${HOME_DIR}/source_code

# ---------------------------------------------------------------------------------------
# MuJoCo 3.2.0
# ---------------------------------------------------------------------------------------

RUN git clone --branch 3.2.0 --depth 1 \
        https://github.com/google-deepmind/mujoco.git && \
    cmake -S mujoco -B mujoco/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=${HOME_DIR}/Libraries/mujoco && \
    cmake --build mujoco/build --parallel ${BUILD_JOBS} && \
    cmake --install mujoco/build

# ---------------------------------------------------------------------------------------
# Eigen 3.3.9
# Preserve original version for existing robotics infrastructure
# ---------------------------------------------------------------------------------------

RUN curl --fail --location --retry 3 \
        https://gitlab.com/libeigen/eigen/-/archive/3.3.9/eigen-3.3.9.tar.gz \
        -o eigen.tar.gz && \
    tar -xzf eigen.tar.gz && \
    cmake -S eigen-3.3.9 -B eigen-3.3.9/build && \
    cmake --install eigen-3.3.9/build && \
    rm eigen.tar.gz

# ---------------------------------------------------------------------------------------
# Libfranka 0.9.2
# Preserve original version for Panda hardware compatibility
# ---------------------------------------------------------------------------------------

RUN git clone https://github.com/frankaemika/libfranka.git && \
    cd libfranka && \
    git checkout 0.9.2 && \
    git submodule update --init --recursive && \
    cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTS=OFF \
        -DCMAKE_INSTALL_PREFIX=${HOME_DIR}/Libraries/libfranka && \
    cmake --build build --parallel ${BUILD_JOBS} && \
    cmake --install build

# =======================================================================================
# 5. DQ ROBOTICS
# =======================================================================================

RUN add-apt-repository -y ppa:dqrobotics-dev/release && \
    apt-get update && \
    apt-get install -y libdqrobotics && \
    rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 6. ROS 2 CONTROL AND ROBOTICS DEPENDENCIES
# =======================================================================================

RUN apt-get update && apt-get install -y \
        clang-14 \
        clang-format-14 \
        clang-tidy-14 \
        ros-humble-control-msgs \
        ros-humble-xacro \
        ros-humble-ament-cmake-clang-format \
        ros-humble-ament-clang-format \
        ros-humble-ament-flake8 \
        ros-humble-ament-cmake-clang-tidy \
        ros-humble-angles \
        ros-humble-ros2-control \
        ros-humble-realtime-tools \
        ros-humble-control-toolbox \
        ros-humble-controller-manager \
        ros-humble-hardware-interface \
        ros-humble-hardware-interface-testing \
        ros-humble-launch-testing \
        ros-humble-generate-parameter-library \
        ros-humble-controller-interface \
        ros-humble-ros2-control-test-assets \
        ros-humble-joint-state-publisher \
        ros-humble-joint-state-publisher-gui \
        ros-humble-joint-state-broadcaster \
        ros-humble-joint-trajectory-controller \
        ros-humble-robot-state-publisher \
        ros-humble-nav-msgs \
        ros-humble-camera-info-manager \
        ros-humble-warehouse-ros-sqlite \
    && rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 7. MOVEIT AND MOTION PLANNING
# =======================================================================================

RUN apt-get update && apt-get install -y \
        ros-humble-moveit \
        ros-humble-moveit-planners-chomp \
        ros-humble-moveit-planners-ompl \
        ros-humble-rviz2 \
    && rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 8. RQT AND TELEOPERATION
# =======================================================================================

RUN apt-get update && apt-get install -y \
        ros-humble-rqt \
        ros-humble-rqt-common-plugins \
        ros-humble-rqt-controller-manager \
        ros-humble-rqt-robot-steering \
        ros-humble-rqt-tf-tree \
        ros-humble-rqt-graph \
        ros-humble-rqt-reconfigure \
        ros-humble-rqt-plot \
        ros-humble-teleop-twist-keyboard \
        ros-humble-joy \
        ros-humble-teleop-twist-joy \
    && rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 9. CASCADE PERCEPTION AND DATA COLLECTION
# =======================================================================================

RUN apt-get update && apt-get install -y \
        ros-humble-cv-bridge \
        ros-humble-image-transport \
        ros-humble-compressed-image-transport \
        ros-humble-message-filters \
        ros-humble-sensor-msgs \
        ros-humble-geometry-msgs \
        ros-humble-std-msgs \
        ros-humble-std-srvs \
        ros-humble-visualization-msgs \
        ros-humble-diagnostic-msgs \
        ros-humble-tf2-ros \
        ros-humble-tf2-geometry-msgs \
        ros-humble-tf2-sensor-msgs \
        ros-humble-rosbag2 \
        ros-humble-rosbag2-py \
        ros-humble-rosbag2-storage-mcap \
        ros-humble-rosidl-default-generators \
        ros-humble-rosidl-default-runtime \
    && rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 10. GAZEBO SIMULATION SUPPORT
# =======================================================================================

RUN apt-get update && apt-get install -y \
        ros-humble-ros-gz \
    && rm -rf /var/lib/apt/lists/*

# =======================================================================================
# 11. CASCADE PYTHON DEPENDENCIES
#
# IMPORTANT:
# - Python 3.10
# - NumPy 1.26.4
# - OpenCV Contrib 4.11.0.86
# - MediaPipe 0.10.21
# - PyRealSense2 2.55.1.6486
# - Pinocchio through pip (pin), NOT ros-humble-pinocchio
# =======================================================================================

RUN mkdir -p /opt/cascade

COPY tools/requirements.txt /opt/cascade/requirements.txt
COPY tools/constraints.txt /opt/cascade/constraints.txt

ENV PIP_CONSTRAINT=/opt/cascade/constraints.txt

# Preserve compatibility with ROS 2 Python packaging

RUN python3 -m pip install --no-cache-dir \
        pip==24.3.1 \
        setuptools==68.2.2 \
        wheel==0.45.1

# Check dependency resolution before installation

RUN python3 -m pip install \
        --dry-run \
        -r /opt/cascade/requirements.txt

# Install Python dependencies

RUN python3 -m pip install --no-cache-dir \
        -r /opt/cascade/requirements.txt

# =======================================================================================
# 12. PYTORCH GPU SUPPORT
#
# CUDA 12.1 runtime
# Compatible with the NVIDIA driver installed on the host
# =======================================================================================


# =======================================================================================
# 12. PYTORCH AND CUDA DEPENDENCIES
# Install separately to preserve Docker cache on network failure
# =======================================================================================

ENV PIP_DEFAULT_TIMEOUT=3000
ENV PIP_RETRIES=10

# CUDA core libraries
RUN python3 -m pip install --no-cache-dir nvidia-cuda-nvrtc-cu12==12.1.105

RUN python3 -m pip install --no-cache-dir nvidia-cuda-runtime-cu12==12.1.105

RUN python3 -m pip install --no-cache-dir nvidia-cuda-cupti-cu12==12.1.105

# Large NVIDIA libraries
RUN python3 -m pip install --no-cache-dir nvidia-cudnn-cu12==9.1.0.70

RUN python3 -m pip install --no-cache-dir nvidia-cublas-cu12==12.1.3.1

RUN python3 -m pip install --no-cache-dir nvidia-cufft-cu12==11.0.2.54

RUN python3 -m pip install --no-cache-dir nvidia-curand-cu12==10.3.2.106

RUN python3 -m pip install --no-cache-dir nvidia-cusolver-cu12==11.4.5.107

RUN python3 -m pip install --no-cache-dir nvidia-cusparse-cu12==12.1.0.106

RUN python3 -m pip install --no-cache-dir nvidia-nccl-cu12==2.21.5

RUN python3 -m pip install --no-cache-dir nvidia-nvtx-cu12==12.1.105

# Triton compiler
RUN python3 -m pip install --no-cache-dir triton==3.1.0

# Resolve Ubuntu system-installed SymPy conflict
RUN python3 -m pip install --no-cache-dir \
    --ignore-installed mpmath==1.3.0

RUN python3 -m pip install --no-cache-dir \
    --ignore-installed sympy==1.13.1

# Verify SymPy version before downloading PyTorch
RUN python3 -c "import sympy; assert sympy.__version__ == '1.13.1'; print(sympy.__version__)"

# PyTorch
RUN python3 -m pip install --no-cache-dir \
    torch==2.5.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

# TorchVision
RUN python3 -m pip install --no-cache-dir \
    torchvision==0.20.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121


# =======================================================================================
# 13. PYTHON DEPENDENCY VALIDATION
# =======================================================================================

RUN python3 -m pip check

RUN source /opt/ros/humble/setup.bash && \
    python3 -c "\
import sys; \
import numpy as np; \
import cv2; \
import mediapipe as mp; \
import pyrealsense2; \
import pinocchio as pin; \
import scipy; \
import pandas; \
import torch; \
import sklearn; \
import matplotlib; \
import rclpy; \
import cv_bridge; \
import message_filters; \
import rosbag2_py; \
assert sys.version_info[:2] == (3, 10); \
assert np.__version__ == '1.26.4'; \
assert hasattr(mp, 'solutions'); \
assert hasattr(mp.solutions, 'hands'); \
assert hasattr(cv2, 'aruco'); \
print('Python dependency verification passed'); \
print('NumPy:', np.__version__); \
print('OpenCV:', cv2.__version__); \
print('MediaPipe:', mp.__version__); \
print('Pinocchio:', pin.__version__); \
print('PyTorch:', torch.__version__)"

# =======================================================================================
# 14. PINOCCHIO NUMERICAL COMPATIBILITY TEST
# =======================================================================================

RUN python3 -c "\
import pinocchio as pin; \
import numpy as np; \
model = pin.buildSampleModelManipulator(); \
data = model.createData(); \
q = pin.neutral(model); \
pin.forwardKinematics(model, data, q); \
J = pin.computeJointJacobian(model, data, q, model.njoints-1); \
assert np.isfinite(J).all(); \
assert J.shape == (6, model.nv); \
print('Pinocchio numerical verification passed'); \
print('Jacobian shape:', J.shape)"

# =======================================================================================
# 15. CV BRIDGE COMPATIBILITY TEST
# =======================================================================================

RUN source /opt/ros/humble/setup.bash && \
    python3 -c "\
import numpy as np; \
from cv_bridge import CvBridge; \
bridge = CvBridge(); \
image = np.zeros((480, 640, 3), dtype=np.uint8); \
msg = bridge.cv2_to_imgmsg(image, encoding='bgr8'); \
converted = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'); \
assert np.array_equal(image, converted); \
print('CV Bridge compatibility test passed')"

# =======================================================================================
# 16. CASCADE WORKSPACE
# =======================================================================================

RUN mkdir -p \
        ${HOME_DIR}/${WS_NAME}/src \
        ${HOME_DIR}/${WS_NAME}/build \
        ${HOME_DIR}/${WS_NAME}/install \
        ${HOME_DIR}/${WS_NAME}/log

WORKDIR ${HOME_DIR}/${WS_NAME}

# =======================================================================================
# 17. ROSDEP INITIALIZATION
# =======================================================================================

RUN if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then \
        rosdep init; \
    fi

# =======================================================================================
# 18. ENVIRONMENT CONFIGURATION
# =======================================================================================

ENV HOME=${HOME_DIR}

ENV CASCADE_WS=${HOME_DIR}/${WS_NAME}

ENV LD_LIBRARY_PATH=${HOME_DIR}/Libraries/libfranka/lib:${HOME_DIR}/Libraries/mujoco/lib:${LD_LIBRARY_PATH}

ENV CMAKE_PREFIX_PATH=${HOME_DIR}/Libraries/libfranka:${HOME_DIR}/Libraries/mujoco

RUN echo 'source /opt/ros/humble/setup.bash' >> ${HOME_DIR}/.bashrc && \
    echo 'export CMAKE_PREFIX_PATH="$HOME/Libraries/libfranka:$HOME/Libraries/mujoco:$CMAKE_PREFIX_PATH"' \
        >> ${HOME_DIR}/.bashrc && \
    echo 'export LD_LIBRARY_PATH="$HOME/Libraries/libfranka/lib:$HOME/Libraries/mujoco/lib:$LD_LIBRARY_PATH"' \
        >> ${HOME_DIR}/.bashrc && \
    echo 'if [ -f "$CASCADE_WS/install/setup.bash" ]; then source "$CASCADE_WS/install/setup.bash"; fi' \
        >> ${HOME_DIR}/.bashrc && \
    echo 'alias cascade="cd $CASCADE_WS"' \
        >> ${HOME_DIR}/.bashrc && \
    echo 'alias cascade_build="cd $CASCADE_WS && colcon build --symlink-install --parallel-workers 4"' \
        >> ${HOME_DIR}/.bashrc

# =======================================================================================
# 19. SAVE INSTALLED DEPENDENCY VERSIONS
# =======================================================================================

RUN python3 -m pip freeze \
        > /opt/cascade/installed-python-packages.txt

RUN dpkg-query -W \
        > /opt/cascade/installed-system-packages.txt

# =======================================================================================
# 20. USER PERMISSIONS
# =======================================================================================

RUN chown -R developer:developer ${HOME_DIR}

USER developer

RUN rosdep update

WORKDIR ${HOME_DIR}/${WS_NAME}

CMD ["bash"]
