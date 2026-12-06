# Dynamic Context Matrix (DCM)

Transformer tabanlı LLM'lerde uzun konuşma geçmişini büyüyen bir KV cache yerine sabit boyutlu, konuşmaya özel dinamik düşük rank'lı ağırlık matrislerinde (`Dynamic LoRA`) saklamayı amaçlayan araştırma kodu.

Mimari tasarımın ayrıntıları için [dynamic-context-matrix.md](dynamic-context-matrix.md) dosyasına bakın.

## Neden `Qwen/Qwen3-0.6B` (ve `Qwen/Qwen3-1.7B`)?

* **Saf yoğun (dense) Transformer mimarisi:** `Qwen3-0.6B` ve `Qwen3-1.7B` standart GQA + SwiGLU katmanları kullanır. (Hibrit linear-attention/DeltaNet state içeren `Qwen3.5` gibi modeller deney sonucunu karıştıracağı için başlangıçta saf KV-cache tabanlı `Qwen3` tercih edilmiştir.)
* **Hızlı iterasyon + tek satırda ölçekleme:** Tüm mimari testleri `Qwen/Qwen3-0.6B` üzerinde saniyeler/dakikalar içinde doğrulayıp, yalnızca `--model-name Qwen/Qwen3-1.7B` parametresiyle üst modele geçebilirsiniz.
* **Instruct + `enable_thinking=False`:** Teacher–Student distillation aşamasında öğretmenin soruları doğrudan yanıtlayabilmesi için Instruct sürümü, düşünme token'larını kapatarak (`enable_thinking=False`) kullanılır.

## Proje Yapısı

```text
lor/
├── dynamic-context-matrix.md          # Araştırma önerisi
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── phase0_sanity.yaml             # Faz 0: Kapasite doğrulama konfigürasyonu
│   └── phase1_singleshot.yaml         # Faz 1: Single-shot Memory Writer eğitimi
├── src/dcm/
│   ├── config.py                      # YAML <-> dataclass konfigürasyonları
│   ├── dynamic_lora.py                # Static + Dynamic LoRA katmanı ve Memory State
│   ├── memory_writer.py               # Perceiver / Cross-Attention Memory Writer
│   ├── model.py                       # DCMModel (Teacher/Student/Encoder sarmalayıcı)
│   ├── losses.py                      # Top-k KL distillation + NTP loss
│   └── data/synthetic.py              # Sıfır sızıntılı sentetik veri üreteci
├── scripts/
│   ├── phase0_sanity.py               # Faz 0 üst sınır kapasite testi
│   ├── train_phase1.py                # Faz 1 eğitim scripti
│   └── eval_baselines.py              # Full Context vs Sliding Window vs DCM karşılaştırması
├── notebooks/
│   └── colab_g4_quickstart.ipynb      # Colab G4 (RTX PRO 6000) hızlı başlangıç
└── tests/
    └── test_synthetic_data.py         # Saf Python birim testleri
```

## Colab G4 (RTX PRO 6000) Üzerinde Çalıştırma

1. Kodu Colab'a yükleyin (veya Drive/GitHub üzerinden çekin) ve runtime'ı **G4 GPU** seçin.
2. Bağımlılıkları kurun:
   ```bash
   pip install -r requirements.txt
   pip install -e . --no-deps
   ```
3. **Faz 0 — Kapasite doğrulama (Memory Writer olmadan):**
   ```bash
   python3 scripts/phase0_sanity.py --config configs/phase0_sanity.yaml
   ```
4. **Faz 1 — Single-Shot Memory Writer + Static LoRA eğitimi:**
   ```bash
   python3 scripts/train_phase1.py --config configs/phase1_singleshot.yaml
   ```
5. **Baseline karşılaştırması (`test` split):**
   ```bash
   python3 scripts/eval_baselines.py --config configs/phase1_singleshot.yaml --checkpoint runs/phase1/best.pt
   ```

`Qwen/Qwen3-1.7B` ile çalıştırmak için herhangi bir komuta `--model-name Qwen/Qwen3-1.7B` eklemeniz yeterlidir.
