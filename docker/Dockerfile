FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,video,utility

ENV QT_X11_NO_MITSHM=1
ENV XDG_RUNTIME_DIR=/tmp/runtime-root

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev build-essential \
    ffmpeg libgl1 libglib2.0-0 \
    sudo curl git iproute2 xz-utils \
    libegl1 libfontconfig1 libdbus-1-3 fonts-dejavu-core \
    libxkbcommon0 libxkbcommon-x11-0 \
    libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
    libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xfixes0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp/runtime-root && chmod 700 /tmp/runtime-root

RUN curl -L https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz \
        | tar xJ -C /opt \
    && ln -s /opt/ffmpeg-master-latest-linux64-gpl/bin/ffmpeg /usr/local/bin/ffmpeg-vmaf \
    && ffmpeg-vmaf -hide_banner -filters | grep -q libvmaf

WORKDIR /app

RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

RUN pip3 install --no-cache-dir \
    torch torchvision numpy \
    torchsr qai-hub-models torch-enhance super-image \
    av PySide6

RUN pip3 uninstall -y opencv-python opencv-contrib-python 2>/dev/null || true \
    && pip3 install --no-cache-dir --force-reinstall --no-deps opencv-python-headless

CMD ["/bin/bash"]
