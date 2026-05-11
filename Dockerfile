# Use NVIDIA CUDA base image for GPU support
FROM nvidia/cuda:12.9.1-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CONDA_DIR=/opt/conda
ENV PATH=$CONDA_DIR/bin:$PATH

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    bzip2 \
    ca-certificates \
    curl \
    cmake \
    git \
    graphviz \
    coinor-libclp-dev \
    libceres-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libxi-dev \
    libxinerama-dev \
    libxcursor-dev \
    libxxf86vm-dev \
    python3-dev \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && apt-get autoclean && apt-get clean

# Boost
RUN apt-get -y install libboost-iostreams-dev libboost-program-options-dev libboost-system-dev libboost-serialization-dev

# CGAL
RUN apt-get -y install libcgal-dev libcgal-qt5-dev

# GLFW3
RUN apt-get -y install freeglut3-dev libglew-dev libglfw3-dev

# OpenCV (re-run apt-get update to get fresh package lists)
RUN apt-get update && apt-get install -yq libopencv-dev && apt-get clean

# Eigen
RUN git clone https://gitlab.com/libeigen/eigen --branch 3.4; \
    mkdir eigen_build && cd eigen_build; \
    cmake -DCMAKE_BUILD_TYPE=RELEASE -DCMAKE_INSTALL_PREFIX="/usr/local/include/eigen32" . ../eigen; \
    make -j$(nproc) && make install; \
    cd .. && rm -rf eigen_build

# VCGLib
RUN git clone https://github.com/cdcseacave/VCG.git vcglib

RUN git clone https://github.com/jlblancoc/nanoflann.git && \
    cd nanoflann && mkdir build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local && \
    make -j$(nproc) && make install && \
    cd ../.. && rm -rf nanoflann


# Build OpenMVS v2.3.0 (disable hard dependency on JPEG XL/libjxl)
RUN git clone https://github.com/cdcseacave/openMVS.git && \
    cd openMVS && git checkout ff890b1 && cd .. && \
    sed -i 's|<CGAL/AABB_traits_3.h>|<CGAL/AABB_tree.h>|g' openMVS/libs/MVS/SceneReconstruct.cpp && \
    sed -i 's|<CGAL/AABB_triangle_primitive_3.h>|<CGAL/AABB_triangle_primitive.h>|g' openMVS/libs/MVS/SceneReconstruct.cpp && \
    sed -i 's/REQUIRED IMPORTED_TARGET/IMPORTED_TARGET/' openMVS/libs/IO/CMakeLists.txt && \
    sed -i 's/IMWRITE_JPEGXL_QUALITY/IMWRITE_JPEG_QUALITY/' openMVS/libs/Common/Types.inl && \
    sed -i '/case 90: return 128;/a\    case 120: return 128; \/\/ SM 12.0 (Blackwell)' openMVS/libs/MVS/DepthMap.cu 2>/dev/null || true && \
    mkdir openMVS_build && cd openMVS_build && \
    cmake -DCMAKE_BUILD_TYPE=Release \
      -DVCG_ROOT=/vcglib \
      -DEIGEN3_INCLUDE_DIR=/usr/local/include/eigen32/include/eigen3 \
      -DPython3_ROOT_DIR=$(which python3) \
      -DCMAKE_CUDA_ARCHITECTURES="89-real;90-real;120" \
      -DCMAKE_INSTALL_PREFIX="/opt" \
      -DCUDA_NVCC_FLAGS="--expt-relaxed-constexpr" \
      ../openMVS && \
  make -j$(nproc) && make install && \
  cd .. && rm -rf openMVS_build

# Install cmvs-pmvs
RUN git clone https://github.com/pmoulon/CMVS-PMVS cmvs-pmvs; \
  mkdir cmvs_pmvs_build && cd cmvs_pmvs_build; \
  cmake ../cmvs-pmvs/program -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt; \
  make -j$(nproc) && make install; \
  cd .. && rm -rf cmvs_pmvs_build

# Add binaries to path
ENV PATH=$PATH:/opt/bin:/opt/bin/OpenMVS

# Install Miniconda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-py312_24.11.1-0-Linux-x86_64.sh -O ~/miniconda.sh && \
    /bin/bash ~/miniconda.sh -b -p $CONDA_DIR && \
    rm ~/miniconda.sh && \
    $CONDA_DIR/bin/conda clean --all -y

# Copy environment file only (dance_code copied later to maximize cache)
COPY environment.yml /tmp/environment.yml

# Create a user with configurable UID/GID to match host user
ARG USER_ID=1000
ARG GROUP_ID=1000
ARG USERNAME=dockeruser

# Expose UID/GID as environment vars so /fix_permissions.sh can use them at runtime
ENV USER_ID=${USER_ID} GROUP_ID=${GROUP_ID}

# Create group and user
RUN groupadd -g ${GROUP_ID} ${USERNAME} && \
    useradd -u ${USER_ID} -g ${GROUP_ID} -m -s /bin/bash ${USERNAME}

# Set working directory
WORKDIR /workspace

# Configure conda to avoid Anaconda defaults
RUN conda config --system --remove channels defaults || true && \
    conda config --system --add channels conda-forge && \
    conda config --system --set channel_priority strict

# Create isolated 'dance' conda environment (avoid mutating base)
RUN conda remove -n base -y conda-anaconda-tos || true && \
    conda install -n base -y mamba python=3.12 && \
    conda clean --all -y && \
    mamba env create -n dance -y -f /tmp/environment.yml && \
    conda clean --all -y

# Install PyTorch + colmap inside 'dance' environment
RUN conda run -n dance pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 && \
    conda install -n dance -c conda-forge -y colmap && \
    conda clean --all -y

# Make conda activate command available and set env on PATH
RUN echo "source activate dance" > ~/.bashrc
ENV PATH=/opt/conda/envs/dance/bin:/opt/conda/bin:$PATH
ENV ACCELERATE_MIXED_PRECISION=no


# Set environment variables for the processing
ENV PYTHONPATH=/workspace/dance_code

# CUDA environment variables for stability
# Prevent CUDA from caching contexts that may become stale
ENV CUDA_CACHE_DISABLE=1
# Force CUDA to release memory aggressively
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
# Disable TF32 for more stable numerics (optional, may reduce performance slightly)
# ENV NVIDIA_TF32_OVERRIDE=0

# Copy code AFTER conda environment is created (maximizes cache reuse)
COPY dance_code/ /workspace/dance_code/

# Copy and setup the main processing script
COPY process_pipeline.py /workspace/process_pipeline.py

# Make the scripts executable
RUN chmod +x /workspace/process_pipeline.py

# Check if colmap is installed
RUN colmap --help >/dev/null 2>&1 && colmap model_converter --help >/dev/null 2>&1

# Change ownership of workspace to the user
RUN chown -R ${USERNAME}:${USERNAME} /workspace

# Create a script to fix output permissions
RUN echo '#!/bin/bash' > /fix_permissions.sh && \
    echo 'echo "Fixing output directory permissions..."' >> /fix_permissions.sh && \
    echo 'if [ -d "/data/output" ]; then' >> /fix_permissions.sh && \
    echo '    chown ${USER_ID}:${GROUP_ID} /data/output 2>/dev/null || true' >> /fix_permissions.sh && \
    echo '    find /data/output -maxdepth 1 -exec chown ${USER_ID}:${GROUP_ID} {} \; 2>/dev/null || true' >> /fix_permissions.sh && \
    echo 'fi' >> /fix_permissions.sh && \
    echo 'exec "$@"' >> /fix_permissions.sh && \
    chmod +x /fix_permissions.sh

# Switch to the created user
USER ${USERNAME}

# Set the entry point with permission fix
ENTRYPOINT ["/fix_permissions.sh", "python", "/workspace/process_pipeline.py", "--config", "/config.yaml", "--docker"] 