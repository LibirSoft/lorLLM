# Dynamic Context Matrix (DCM)

> **Araştırma önerisi:** Transformer tabanlı LLM'lerde uzun konuşma geçmişini, büyüyen bir KV cache yerine konuşmaya özel, sabit boyutlu ve dinamik düşük rank'lı ağırlık matrislerinde temsil etmek.

## 1. Problem

Mevcut Transformer mimarilerinde model ağırlıkları inference sırasında sabit kalır. Konuşma geçmişi context window içerisinde tutulur ve geçmiş token'ların key/value temsilleri KV cache'te saklanır.

Konuşma uzadıkça:

- KV cache'in bellek tüketimi artar.
- Full attention kullanan modellerde yeni token üretmenin attention maliyeti artar.
- Context window sınırına ulaşıldığında eski bilgiler silinir, özetlenir veya haricî bir retrieval mekanizmasıyla geri getirilir.
- Uzun context içerisinde ilgili bilgilerin doğru kullanılması her zaman garanti değildir.

Temel soru: **Bir LLM'i, geçmiş konuşmayı token dizisi olarak taşımak yerine sabit boyutlu bir ağırlık matrisinden okuyacak şekilde eğitebilir miyiz?**

## 2. Önerilen yaklaşım

LoRA'yı klasik bir fine-tuning yöntemi olmaktan çıkarıp konuşmaya özel bir çalışma belleği (working memory) olarak kullanmak.

Buradaki amaç continual learning, kullanıcı kişiselleştirmesi veya kalıcı bilgi öğrenimi değildir. Modelin genel bilgisi ve yetenekleri inference sırasında değişmez. Yalnızca mevcut konuşmanın geçici durumu değişir.

Sistem dört ana bileşenden oluşur:

| Bileşen | Görevi | Inference sırasında |
|---|---|---|
| Base model | Genel dil ve akıl yürütme yetenekleri | Frozen |
| Static LoRA | Modelin parametrik hafızayı kullanmayı öğrenmesi | Frozen |
| Memory Writer | Yeni bağlamı mevcut hafızaya işlemesi | Ağırlıkları frozen |
| Dynamic Context Matrix | Konuşmanın geçici hafızası | Mutable |

Static LoRA eğitimden sonra base model ile birleştirilebilir. Dynamic Context Matrix ise hiçbir zaman kalıcı olarak base model ile birleştirilmez. Her session kendi matrislerine sahiptir ve session sona erdiğinde bu durum sıfırlanabilir.

## 3. Mimari

```mermaid
flowchart TD
    X[New tokens] --> L[Bounded local context]
    L --> E[Memory Writer]
    M[Previous context matrix] --> E
    E --> N[Updated context matrix]
    N --> D[Dynamic LoRA branch]
    L --> F[Frozen LLM + Static LoRA]
    D --> F
    F --> Y[Output tokens]
    N -. Next update .-> M
```

### 3.1. Matematiksel temsil

Standart LoRA uygulanan bir linear layer için önerilen işlem:

$$
y_t = W_{base}x_t + \frac{\alpha_s}{r_s}B_sA_sx_t + \frac{\alpha_d}{r_d}B_tA_tx_t
$$

- $W_{base}$: Orijinal model ağırlıkları.
- $A_s, B_s$: Kalıcı olarak eğitilen ve inference sırasında dondurulan Static LoRA matrisleri.
- $A_t, B_t$: Mevcut konuşmanın geçici context matrisleri.
- $r_s, r_d$: İlgili adapter'ların rank değerleri.
- $x_t$: İlgili katmanın mevcut token için hidden state'i.

Dynamic LoRA'nın temsil ettiği durum:

$$
M_t = (A_t, B_t)
$$

Memory Writer'ın görevi:

$$
M_{t+1} = f_\theta(M_t, C_t)
$$

Burada $C_t$ yeni gelen veya local context'ten çıkarılacak token bloğunu, $\theta$ ise önceden eğitilmiş Memory Writer ağırlıklarını temsil eder.

Bu yapı recurrent bir state oluşturur. Yeni hafızanın hesaplanabilmesi için konuşmanın tamamının yeniden okunması gerekmez.

### 3.2. Alternatif: Sabit A, dinamik B

Her iki düşük rank'lı matrisi güncellemek yerine A matrisi eğitim sırasında öğrenilip dondurulabilir:

$$
\Delta W_t = B_t A_{fixed}
$$

Memory Writer bu durumda yalnızca B matrisini üretir veya günceller. Bu yöntem session başına bellek tüketimini ve yazma mekanizmasının karmaşıklığını azaltabilir. Buna karşılık hafızanın temsil kapasitesini sınırlayabilir. İki yaklaşım da deneysel olarak karşılaştırılmalıdır.

## 4. Modelin eğitilmesi

Normal bir LLM, dinamik LoRA ağırlıklarını çalışma belleği olarak kullanmak üzere eğitilmemiştir. Bu nedenle inference sırasında konuşma verileriyle sıradan LoRA fine-tuning yapmak yerine, modele önceden **hafızayı okuma ve yazma mekanizması** öğretilmelidir.

Bu aşama sıfırdan pretraining olmak zorunda değildir. Mevcut bir pretrained LLM dondurularak Static LoRA ve Memory Writer birlikte eğitilebilir.

### 4.1. Teacher–Student distillation

Aynı pretrained model teacher ve student için kullanılabilir.

```mermaid
flowchart TD
    C[Full conversation context] --> T[Teacher: full context LLM]
    C --> E[Recurrent Memory Writer]
    E --> M[Dynamic context matrix]
    M --> S[Student: frozen LLM + Static LoRA]
    Q[Same query / recent tokens] --> T
    Q --> S
    T --> P[Teacher token distribution]
    S --> R[Student token distribution]
    P --> K[Distillation loss]
    R --> K
```

Teacher konuşmanın tamamını görür. Student ise yalnızca dinamik context matrix ve küçük bir local context üzerinden aynı cevabı üretmeye çalışır.

Örnek eğitim hedefi:

$$
\mathcal{L} = \lambda_{KD}D_{KL}(p_T \parallel p_S) + \lambda_{LM}\mathcal{L}_{NTP}
$$

- KL divergence: Student'ın teacher token olasılık dağılımını taklit etmesini sağlar.
- Next-token prediction: Student'ın hedef token'ları doğru üretmesini destekler.

İhtiyaç duyulursa doğrudan bilgi hatırlama, eski bilgiyi koruma veya güncellenmiş bilgiyi doğru kullanma hedefleri de eklenebilir.

### 4.2. Recurrent training

Tek bir context'i matrise sıkıştırmayı öğrenmek yeterli değildir. Modelin çok sayıda ardışık memory update boyunca bilgiyi korumayı öğrenmesi gerekir.

```text
M0 = empty_memory
M1 = writer(M0, chunk_1)
M2 = writer(M1, chunk_2)
M3 = writer(M2, chunk_3)
...
Mn = writer(Mn-1, chunk_n)
```

Eğitim sırasında farklı adımlarda geçmiş bilgiye yönelik sorular sorulur. Gradients, uygun uzunluktaki unroll üzerinden Memory Writer ve Static LoRA'ya aktarılır. Uzun unroll'lar eğitim belleğini artıracağından truncated backpropagation veya checkpointing denenebilir; bunların uzun vadeli hatırlamaya etkisi ayrıca ölçülmelidir.

Eğitim tamamlandığında Memory Writer ve Static LoRA dondurulur. Inference sırasında gradient descent veya optimizer gerekmemesi hedeflenir; yalnızca forward pass ile session state güncellenir.

## 5. Inference akışı

1. Yeni konuşma için boş bir context matrix oluşturulur.
2. Model kısa bir local context kullanarak normal token üretimine başlar.
3. Local context sınırına yaklaşıldığında eski token bloğu Memory Writer tarafından mevcut context matrix'e işlenir.
4. İşlenen eski token'lar local context ve KV cache'ten çıkarılır.
5. Model yeni context matrix ve kalan local context ile üretime devam eder.
6. Konuşma sona erdiğinde session matrix silinir; kalıcı model ağırlıkları değişmeden kalır.

Önemli ayrıntı: Dynamic LoRA değiştiğinde mevcut KV cache'in bir kısmı eski ağırlıklarla hesaplanmış olabilir. İlk prototipte her memory update sonrasında kalan kısa local context'in KV cache'ini yeniden hesaplamak, doğruluk açısından daha güvenli bir baseline oluşturur. Sonraki aşamada cache invalidation maliyeti mimari değişikliklerle azaltılabilir.

## 6. Bellek avantajı

Varsayımsal bir Transformer:

- 32 layer
- Hidden size: 4096
- 8 KV head
- Head dimension: 128
- BF16 (2 byte)
- Dynamic LoRA rank: 16
- Her layer'da yalnızca bir adet 4096 × 4096 linear matrise adapter uygulanması

Standart KV cache:

$$
\text{KV bytes} = 2 \times L \times H_{KV} \times d_{head} \times T \times b
$$

Dynamic LoRA session state:

$$
\text{Memory bytes} = L \times r \times (d_{in} + d_{out}) \times b
$$

| Konuşma uzunluğu | Standart KV cache | Dynamic LoRA | LoRA + 512 token local KV cache |
|---:|---:|---:|---:|
| 8 Ki token | 1 GiB | 8 MiB | 72 MiB |
| 32 Ki token | 4 GiB | 8 MiB | 72 MiB |
| 128 Ki token | 16 GiB | 8 MiB | 72 MiB |
| 1024 Ki token | 128 GiB | 8 MiB | 72 MiB |

128 Ki token seviyesinde bu örneğin yalnızca dinamik adapter state'i, KV cache'ten 2048 kat küçüktür. 512 token'lık local KV cache de dahil edildiğinde session belleği yaklaşık 228 kat küçülür.

Bu teorik bir depolama hesabıdır; ölçülmüş bir performans sonucu değildir. Model ağırlıkları, Memory Writer, geçici activation'lar, allocator maliyetleri ve ek adapter hedefleri dahil değildir. Ayrıca iki yöntemin eşit miktarda bilgiyi eşit doğrulukla temsil ettiği varsayılmamaktadır.

## 7. Beklenen karmaşıklık

| Özellik | Full-attention Transformer | Dynamic Context Matrix |
|---|---|---|
| Session belleği | O(T) | O(1), sabit rank ve local window ile |
| Yeni token'ın attention maliyeti | O(T) | O(w), sabit local window ile |
| Geçmişe erişim | Token-level attention | Parametrik hafıza |
| Hafıza güncellemesi | KV append | Öğrenilmiş recurrent update |
| Inference sırasında backpropagation | Yok | Hedef: yok |
| Kalıcı ağırlık güncellemesi | Yok | Yok |
| Bilgi saklama | Ayrı KV temsilleri | Kayıplı, sıkıştırılmış temsil |

$T$ toplam geçmiş token sayısını, $w$ sabit local window uzunluğunu gösterir. Memory Writer, dinamik adapter işlemleri ve KV cache yeniden hesaplama maliyetleri ayrıca hesaba katılmalıdır. Sabit bellek tüketimi tek başına daha hızlı inference garantisi değildir.

## 8. Açık araştırma problemleri

- **Memory capacity:** Sabit rank'lı bir state ne kadar kullanışlı bilgiyi saklayabilir? Sınırsız geçmişi sonlu bir state içinde kayıpsız saklamak mümkün değildir.
- **Memory interference:** Yeni bilgiler yazılırken eski bilgiler ne ölçüde bozulur?
- **Exact recall:** İsim, sayı, kod, rastgele ID ve verbatim metin gibi ayrıntılar doğru geri çağrılabilir mi?
- **Temporal reasoning:** Model bir bilginin ne zaman söylendiğini, sonradan değişip değişmediğini veya hangi konuşmacıya ait olduğunu anlayabilir mi?
- **Training stability:** Kısa memory update zincirleriyle eğitilen model çok daha uzun konuşmalara genelleme yapabilir mi?
- **Inference efficiency:** Memory Writer ve cache refresh maliyeti, uzun attention maliyetinden elde edilen kazancı ortadan kaldırıyor mu?
- **Adapter placement:** Attention Q/K/V/O veya MLP projeksiyonlarından hangileri hafızayı kullanmak için en uygun hedefler?
- **Session isolation:** Farklı session'lar birbirlerinin dinamik adapter'larını görmeden aynı base modeli paylaşabilir mi?

## 9. RTX 5090 ile proof of concept

İlk aşamada amaç en güçlü modeli elde etmek değil, hafıza mekanizmasının gerçekten çalışıp çalışmadığını ölçmek olmalı.

| Bileşen | Önerilen başlangıç |
|---|---|
| GPU | RTX 5090, 32 GB VRAM |
| Base model | Qwen3-0.6B veya Qwen3-1.7B |
| Base model precision | BF16 |
| Static LoRA rank | 32 |
| Dynamic LoRA rank | 16, 32, 64, 128 |
| Local context | 512 token |
| Memory update interval | 256 token |
| Training sequence | 4096–8192 token (belleğe göre) |
| Framework | PyTorch + PEFT / custom dynamic linear layers |
| Training objective | Distillation + next-token prediction |

PEFT standart Static LoRA için kullanılabilir. Differentiable ve session bazlı Dynamic LoRA için custom PyTorch katmanları gerekebilir. Bu konfigürasyon ölçülmüş bir VRAM garantisi değil, deneysel başlangıç noktasıdır.

### Deney aşamaları

1. **Single-shot compression:** Tek bir token bloğunu context matrix'e dönüştürüp bilgi hatırlama doğruluğunu ölçmek.
2. **Recurrent updates:** Aynı state'e ardışık token blokları yazmak ve eski bilginin korunmasını ölçmek.
3. **Long-context extrapolation:** Eğitim uzunluğundan daha uzun konuşmalarda (ör. 32K, 100K) test etmek.
4. **Performance:** Session belleği, peak VRAM, memory update latency, first-token latency ve tokens/s değerlerini ölçmek.
5. **Ablation:** Fixed A vs. dynamic A/B, farklı rank, adapter placement ve local window boyutlarını karşılaştırmak.

### Baseline'lar ve metrikler

| Baseline | Açıklama |
|---|---|
| Full context | Kalite referansı (modelin desteklediği uzunlukta) |
| Sliding window | Yalnızca sabit boyutlu local context |
| Context compaction | Eski token'ların metinsel özetle değiştirilmesi |
| Latent memory | Sabit sayıda öğrenilmiş memory token / latent state |
| Dynamic Context Matrix | Önerilen düşük rank'lı parametrik memory |

Ölçümler: exact-match recall, semantic recall, multi-hop reasoning, çelişkili bilgi güncelleme doğruluğu, uzun konuşmalarda kalite düşüşü, session başına bellek ve inference maliyeti. Mümkün olduğunda baseline'lar eşit bellek bütçesiyle de karşılaştırılmalıdır.

## 10. İlgili araştırmalar

Bu önerinin literatürle önemli ölçüde kesiştiği düşünülmektedir. Yenilik iddiasında bulunmadan önce çalışmaların mimari ve eğitim yöntemleri ayrıntılı karşılaştırılmalıdır.

- [Doc-to-LoRA — Sakana AI](https://pub.sakana.ai/doc-to-lora/): Context'i düşük rank'lı ağırlıklara dönüştürmek için hypernetwork yaklaşımı.
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663): Inference sırasında güncellenen neural memory yaklaşımı.
- [End-to-End Test-Time Training](https://github.com/test-time-training/e2e): Context'i model ağırlıklarına işleyen test-time training yaklaşımı.
- [Context as Low-Rank Weights: Bounded Parametric Dynamic Memory for Long-Context Modeling — PARADE](https://openreview.net/forum?id=ndegfU6uMP): Önerilen mimariye yakın görünen çalışma. Tam metni ve deneysel sonuçları henüz doğrulanmadığından ayrıntılı karşılaştırma yapılmamıştır.

## 11. Tartışılması gereken temel hipotez

Bir pretrained Transformer, uygun bir eğitim süreci ve öğrenilmiş Memory Writer ile, geçmiş konuşmanın kendisini değil, cevap üretmek ve akıl yürütmek için gerekli temsilini düşük rank'lı geçici ağırlıklarda taşıyabilir mi?

Bu yaklaşımın hedefi fiziksel context window'u mutlaka tamamen kaldırmak değil, toplam konuşma uzunluğundan bağımsız, sınırlı boyutlu bir working memory oluşturmaktır.

**Modelin zekâsı ve kalıcı ağırlıkları sabit kalır. Konuşma boyunca değişen tek şey geçici çalışma belleğidir.**

Başarı kriteri, sabit session memory bütçesi altında mevcut context compaction ve diğer memory yöntemlerine göre daha iyi kalite/maliyet dengesi elde edebilmektir.
