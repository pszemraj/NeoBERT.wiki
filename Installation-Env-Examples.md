This page will contain some example (working!) environments


## 5090

For my personal machine w/ a single 5090:

```yml
name: neobert
channels:
  - conda-forge
dependencies:
  - _libgcc_mutex=0.1=conda_forge
  - _openmp_mutex=4.5=2_gnu
  - bzip2=1.0.8=hda65f42_8
  - ca-certificates=2025.8.3=hbd8a1cb_0
  - ld_impl_linux-64=2.44=h1423503_1
  - libexpat=2.7.1=hecca717_0
  - libffi=3.4.6=h2dba641_1
  - libgcc=15.1.0=h767d61c_5
  - libgcc-ng=15.1.0=h69a702a_5
  - libgomp=15.1.0=h767d61c_5
  - liblzma=5.8.1=hb9d3cd8_2
  - libnsl=2.0.1=hb9d3cd8_1
  - libsqlite=3.50.4=h0c1763c_0
  - libuuid=2.41.1=he9a06e4_0
  - libxcrypt=4.4.36=hd590300_1
  - libzlib=1.3.1=hb9d3cd8_2
  - ncurses=6.5=h2d0b736_3
  - openssl=3.5.3=h26f9b46_0
  - pip=25.2=pyh8b19718_0
  - python=3.11.13=h9e4cc4f_0_cpython
  - readline=8.2=h8c095d6_2
  - setuptools=80.9.0=pyhff2d567_0
  - tk=8.6.13=noxft_hd72426e_102
  - tzdata=2025b=h78e105d_0
  - wheel=0.45.1=pyhd8ed1ab_1
  - pip:
    - Pygments==2.19.2
    - asttokens==3.0.0
    - backcall==0.2.0
    - black==25.1.0
    - click==8.2.1
    - decorator==5.2.1
    - executing==2.2.0
    - flash_attn==2.8.0.post2
    - hf_transfer==0.1.9
    - ipython==8.0.1
    - isort==6.0.1
    - jedi==0.19.2
    - matplotlib-inline==0.1.7
    - mypy_extensions==1.1.0
    - ninja==1.11.1.4
    - packaging==25.0
    - parso==0.8.4
    - pathspec==0.12.1
    - pexpect==4.9.0
    - pickleshare==0.7.5
    - platformdirs==4.3.8
    - prompt_toolkit==3.0.51
    - ptyprocess==0.7.0
    - pure_eval==0.2.3
    - ruff==0.13.1
    - stack-data==0.6.3
    - traitlets==5.14.3
    - uv==0.8.8
    - wcwidth==0.2.13

prefix: "/home/pszemraj/miniforge3/envs/neobert"
```

pip freeze

```
accelerate==1.10.0
aiohappyeyeballs==2.6.1
aiohttp==3.12.15
aiosignal==1.4.0
annotated-types==0.7.0
asttokens==3.0.0
attrs==25.3.0
backcall==0.2.0
black==25.1.0
certifi==2025.8.3
charset-normalizer==3.4.3
click==8.2.1
datasets==3.6.0
decorator==5.2.1
deepspeed==0.17.4
dill==0.3.8
einops==0.8.1
eval_type_backport==0.2.2
evaluate==0.4.5
executing==2.2.0
filelock==3.18.0
flash_attn==2.8.0.post2
frozenlist==1.7.0
fsspec==2025.7.0
gitdb==4.0.12
GitPython==3.1.45
hf-xet==1.1.7
hf_transfer==0.1.9
hjson==3.1.0
huggingface-hub==0.34.4
idna==3.10
ipython==8.0.1
isort==6.0.1
jedi==0.19.2
Jinja2==3.1.6
joblib==1.5.1
libaio==0.9.3
markdown-it-py==3.0.0
MarkupSafe==3.0.2
matplotlib-inline==0.1.7
mdurl==0.1.2
mpmath==1.3.0
msgpack==1.1.1
mteb==1.38.39
multidict==6.6.3
multiprocess==0.70.16
mypy_extensions==1.1.0
-e git+https://github.com/pszemraj/NeoBERT.git@3e956bff0ff8ebf02d65e8a3e388a8410ca7aef6#egg=neobert
networkx==3.5
ninja==1.11.1.4
numpy==2.3.2
nvidia-cublas-cu12==12.9.1.4
nvidia-cuda-cupti-cu12==12.9.79
nvidia-cuda-nvrtc-cu12==12.9.86
nvidia-cuda-runtime-cu12==12.9.79
nvidia-cudnn-cu12==9.10.2.21
nvidia-cufft-cu12==11.4.1.4
nvidia-cufile-cu12==1.14.1.1
nvidia-curand-cu12==10.3.10.19
nvidia-cusolver-cu12==11.7.5.82
nvidia-cusparse-cu12==12.5.10.65
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.27.3
nvidia-nvjitlink-cu12==12.9.86
nvidia-nvtx-cu12==12.9.79
packaging==25.0
pandas==2.3.1
parso==0.8.4
pathspec==0.12.1
pexpect==4.9.0
pickleshare==0.7.5
pillow==11.3.0
platformdirs==4.3.8
polars==1.32.2
prompt_toolkit==3.0.51
propcache==0.3.2
protobuf==6.31.1
psutil==7.0.0
ptyprocess==0.7.0
pure_eval==0.2.3
py-cpuinfo==9.0.0
pyarrow==21.0.0
pydantic==2.11.7
pydantic_core==2.33.2
Pygments==2.19.2
python-dateutil==2.9.0.post0
pytrec_eval-terrier==0.5.7
pytz==2025.2
PyYAML==6.0.2
regex==2025.7.34
requests==2.32.4
rich==14.1.0
ruff==0.13.1
safetensors==0.6.2
scikit-learn==1.7.1
scipy==1.16.1
sentence-transformers==5.1.0
sentry-sdk==2.34.1
six==1.17.0
smmap==5.0.2
stack-data==0.6.3
sympy==1.14.0
threadpoolctl==3.6.0
tokenizers==0.21.4
torch==2.8.0+cu129
torchvision==0.23.0+cu129
tqdm==4.67.1
traitlets==5.14.3
transformers==4.55.0
triton==3.4.0
typing-inspection==0.4.1
typing_extensions==4.14.1
tzdata==2025.2
urllib3==2.5.0
uv==0.8.8
wandb==0.21.1
wcwidth==0.2.13
xformers @ git+https://github.com/facebookresearch/xformers.git@635a8ab2b37e62a432b89071acafe6bc58d508c7
xxhash==3.5.0
yarl==1.20.1
```

system info:

```
System:
  Host: hubbards-research-compute Kernel: 6.14.0-29-generic arch: x86_64
    bits: 64
  Desktop: GNOME v: 46.0 Distro: Ubuntu 24.04.3 LTS (Noble Numbat)
Machine:
  Type: Desktop System: Gigabyte product: B650 GAMING X AX V2 v: N/A
    serial: <superuser required>
  Mobo: Gigabyte model: B650 GAMING X AX V2 v: x.x
    serial: <superuser required> UEFI: American Megatrends LLC. v: F31
    date: 08/14/2024
CPU:
  Info: 8-core AMD Ryzen 7 7700X [MT MCP] speed (MHz): avg: 4148
    min/max: 545/5575
Graphics:
  Device-1: NVIDIA driver: nvidia v: 575.64.03
  Device-2: AMD Raphael driver: amdgpu v: kernel
  Display: x11 server: X.Org v: 21.1.11 with: Xwayland v: 23.2.6 driver: X:
    loaded: amdgpu,nvidia unloaded: fbdev,modesetting,nouveau,radeon,vesa
    dri: radeonsi gpu: nvidia,nvidia-nvswitch resolution: 1: 5120x2880
    2: 2880x5120~60Hz
  API: OpenGL v: 4.6.0 compat-v: 4.5 vendor: nvidia mesa v: 575.64.03
    renderer: NVIDIA GeForce RTX 5090/PCIe/SSE2
Network:
  Device-1: Intel Wi-Fi 6E AX210/AX1675 2x2 [Typhoon Peak] driver: iwlwifi
  Device-2: Realtek RTL8125 2.5GbE driver: r8169
  Device-3: MediaTek Wireless_Device driver: mt7921u type: USB
Drives:
  Local Storage: total: 1.82 TiB used: 652.59 GiB (35.0%)
Info:
  Memory: total: 64 GiB note: est. available: 61.92 GiB
    used: 15.94 GiB (25.7%)
  Processes: 548 Uptime: 9d 57m Shell: Zsh inxi: 3.3.34
```
