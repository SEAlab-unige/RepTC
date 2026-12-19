# RepTC

**Rep**resentation-aware **T**raffic **C**lassification.

[![Paper](https://img.shields.io/badge/IEEE%20TNSM-2026-blue)](https://doi.org/10.1109/TNSM.2026.3763387)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTNSM.2026.3763387-blue)](https://doi.org/10.1109/TNSM.2026.3763387)
[![Python](https://img.shields.io/badge/python-3.x-blue)](https://www.python.org/)

Official code for the paper *RepTC: Representation-Aware Optimization for Efficient Traffic Classification on Edge IoT Devices*, published in IEEE Transactions on Network and Service Management, 2026.

This repository contains a search framework that designs traffic classifiers for devices with very little memory and compute, such as microcontrollers and edge gateways.

Traffic classifiers are usually built by fixing the input representation in advance, deciding how many bytes of a session the model reads and how header fields are anonymized or stripped, and then optimizing only the network architecture. Those choices are not independent. The representation decides what information reaches the model and how much memory and compute the model needs to process it.

RepTC optimizes them together. A single evolutionary loop explores the architecture, the session input length, and the header preprocessing strategy under explicit hardware limits, and returns a configuration that fits the budget you set. Typical results are models of a few tens of thousands of parameters, well under 100 kB of Flash and a few tens of kB of RAM.

---

## 📊 Results

Best models found by RepTC on three public benchmarks (from the paper).

| Model | Dataset | Accuracy | Parameters | Max tensor | FLOPs | Input length |
|---|---|---|---|---|---|---|
| RepTC-ISCX | ISCX VPN-nonVPN | 96.21% | 54.67K | 2.55K | 305.87K | 218 B |
| RepTC-USTC | USTC-TFC2016 | 99.62% | 28.84K | 1.52K | 482.96K | 530 B |
| RepTC-Edge | Edge-IIoTset | 99.97% | 25.34K | 1.14K | 262.44K | 314 B |

The models were deployed on a Raspberry Pi 3B+, an STM32 Nucleo-F401RE, and a XIAO ESP32-C3, with inference latency between 0.63 and 18.59 ms per session.

---

## 📦 Repository structure

### 🧠 [`reptc/`](./reptc/)
The search framework: modular blocks, network builder, hardware measures, and the evolutionary loop that mutates architecture and input representation together.
➡️ [details](./reptc/README.md)

### 📡 [`preprocessing/`](./preprocessing/)
Turns raw `.pcap` traffic into fixed-length session byte sequences, with configurable handling of MAC addresses, IP addresses, and ports. One run per preprocessing strategy.
➡️ [details](./preprocessing/README.md)

---

## ⚙️ How it works

1. **Preprocess.** Extract bidirectional sessions from your `.pcap` files, once per preprocessing strategy, into `.idx3` and `.idx1` files.
2. **Search.** Run the search loop. At each generation it mutates the architecture, the input length, and the preprocessing strategy, discards every candidate that violates the hardware limits, trains the admissible ones, and keeps the best.
3. **Deploy.** The selected model is small enough to quantize and run on a microcontroller or an edge gateway.

The framework is dataset-agnostic: any `.pcap` capture works. The included defaults target the common benchmarks in this area, such as ISCX VPN-nonVPN, USTC-TFC2016, and Edge-IIoTset.

---

## 🚀 Quick start

```bash
git clone https://github.com/SEAlab-unige/RepTC.git
cd RepTC
```

Before running, set your own paths: the `.pcap` folders and output files at the top of `preprocessing/session_preprocessing.py`, and `BASE_DIR` in `reptc/Library_load_and_split_data.py`.

```bash
# 1. sessions from pcap
cd preprocessing
python session_preprocessing.py

# 2. search
cd ../reptc
python B01_NAS.py
```

---

## 📚 Requirements

Python 3.x

```bash
pip install tensorflow keras-flops scikit-learn numpy scapy psutil
```

---

## 📄 Citation

If you use RepTC in your research, please cite:

A. Chehade, E. Ragusa, P. Gastaldo, and R. Zunino, "RepTC: Representation-Aware Optimization for Efficient Traffic Classification on Edge IoT Devices," *IEEE Transactions on Network and Service Management*, 2026, doi: [10.1109/TNSM.2026.3763387](https://doi.org/10.1109/TNSM.2026.3763387).

```bibtex
@article{chehade2026reptc,
  author  = {Chehade, Adel and Ragusa, Edoardo and Gastaldo, Paolo and Zunino, Rodolfo},
  title   = {{RepTC}: Representation-Aware Optimization for Efficient Traffic Classification on Edge {IoT} Devices},
  journal = {IEEE Transactions on Network and Service Management},
  year    = {2026},
  doi     = {10.1109/TNSM.2026.3763387}
}
```

Related work from the same group: [ProtectIT_Unige](https://github.com/SEAlab-unige/ProtectIT_Unige), hardware-aware architecture search for encrypted traffic classification under a fixed input representation.

---

**Keywords:** encrypted traffic classification, network traffic analysis, session-level classification, hardware-aware model design, TinyML, edge AI, IoT security, intrusion detection, microcontroller
