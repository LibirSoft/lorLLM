# lorLLM: Organik Hafıza ve Durumlu (Stateful) LLM Mimarisi

Bu doküman, standart dil modellerini büyüyen `KV-Cache` bağımlılığından kurtarıp, insan bilişine benzer şekilde **kısa süreli öğrenen, gerektiğinde unutan ve bilmediğini içsel olarak hisseden** organik bir yapıya kavuşturmak için alınan mimari kararları özetler.

---

## 1. Temel Felsefe: "Kusursuz Teyp Kaydı"ndan Bilişsel Duruma Geçiş

Mevcut Transformer mimarileri durumsuz (*stateless*) çalışır; her yeni mesajda tüm geçmişi baştan sona tekrar okuyan bir kayıt defteri (*append-only log*) mantığına dayanır. $O(N^2)$ dikkat maliyeti ve şişen `KV-Cache` donanım darboğazı yaratırken, milyonlarca tokenlık ham geçmişi tutmak bilişsel olarak da verimsizdir.

### Mimari İlkeler
* **1 Milyon Bağlam Yanılgısı:** Modelin saatler önceki ilk selamlaşmayı, vazgeçilen fikirleri veya geçici ara çıktıları kelimesi kelimesine hatırlaması gereksizdir.
* **Aktif Unutma Bir Avantajdır:** Uzun bağlamlarda modeller eski, geçersiz kelimelere veya iptal edilmiş kararlara takılıp kalır (*context poisoning*). Önemsiz ve eski detayların silikleşmesi bir hata değil, odaklanmayı sağlayan doğal bir düzenlileştirme (*regularization*) mekanizmasıdır.
* **"O An" Tanımı (Çalışma Belleği):** Modelin aktif hafızasında taşıması gereken şey ham metin geçmişi değil, şu üçlüdür:
  1. **Şu an ne durumdayız?** (Mevcut bağlam ve kısıtlar)
  2. **Şu an ne yapıyoruz?** (Aktif görev)
  3. **En sonunda neye ulaşmaya çalışıyoruz?** (Nihai hedef)
* **Doğal Oturum Yönetimi:** Yeni bir oturum açmak yalnızca dinamik hafıza matrisini sıfırlamaktan ($\Delta W = 0$), oturumu saklamak ise birkaç megabaytlık ağırlık matrisini diske yazmaktan ibarettir.

---

## 2. Mevcut Temel ve Ayrışma Noktası (`lorLLM` Phase 0 – Phase 1 v5)

`lorLLM` (**Dynamic Context Matrix - DCM**), sıfırdan yeni bir omurga (*backbone*) eğitmek yerine, halihazırda eğitilmiş saf ve dondurulmuş bir Transformer modelini (`Qwen3`) ağırlık uzayında durumlu hale getirir.

* **Aktivasyon Uzayı Yerine Parametre Uzayı:** Bağlam, `KV-Cache` içindeki yumuşak tokenlara (*soft-tokens*) sıkıştırılmaz; doğrudan geçici ağırlık deltası ($\Delta W = B A$) olarak modelin katmanlarına enjekte edilir.
* **Deneysel Doğrulama ve Hile Önleme:**
  * `Phase 0` ile rank kapasitesinin teorik üst sınırı doğrulanır.
  * `static_rank=0` kısıtı ve `Swapped-Memory` kontrolleri ile modelin görev şablonunu ezberlemesi (*shortcut learning*) engellenir; bilginin gerçekten dinamik ağırlıklardan okunduğu ($\text{DCM EM} \gg \text{Swapped EM}$) garanti altına alınır.
* **Gram-Whitened Keys (`v5`):** Düşük ranklı matrise birden fazla bilgi yazıldığında oluşan girişimi (*cross-talk / interference*) önlemek için anahtar uzayına Gram matrisi üzerinden beyazlatma (*whitening / ortogonalleştirme*) uygulanır. Böylece LoRA adaptörü, yüksek kapasiteli bir ilişkisel belleğe (*associative memory*) dönüşür.

---

## 3. Alınan Mimari Kararlar (Sonraki Faz Yol Haritası)

### Karar 1: Tek Seferlik Kodlamadan Akış (Streaming) Güncellemesine Geçiş
Sistem, geçmişi tek seferde görüp kodlayan yapıdan çıkarılıp her mesajda matrisini canlı güncelleyen kesintisiz bir akış (*streaming*) mimarisine evrilecektir.

* **Sürpriz / Hata Tabanlı Güncelleme (Gated Delta / RLS Yaklaşımı):** Ham geçmiş metin silindiği için yeni gelen mesaj ($x_t$), mevcut matris ($\Delta W_{t-1}$) üzerindeki karşılığıyla kıyaslanır:
  $$\hat{v}_t = \Delta W_{t-1} k_t$$
  $$e_t = v_t - \hat{v}_t$$
  $$\Delta W_t = \alpha \Delta W_{t-1} + \beta e_t k_t^T$$
* **Organik Güncelleme Davranışı:**
  * Bilinen bir şey tekrar edildiğinde hata ($e_t$) sıfıra yakın olacağı için matris bozulmaz.
  * Fikir veya karar değiştiğinde hata vektörü büyür ve yeni bilgi eski kaydın tam üzerine yazılarak güncellenir (*fact update*).
* **Eğitim Stratejisi:** Uzun sohbetlerde bellek patlamasını önlemek için parçalı geri yayılım (*Truncated BPTT*) ve tam bağlamlı *Teacher* modelden dağılım distilasyonu kullanılacaktır.

### Karar 2: Aktif Çalışma Belleği ile Pasif Arşivin Ayrılması
* **Aktif Bellek (`Dynamic LoRA`):** Sıfır `KV-Cache` büyümesiyle çalışan, sabit boyutlu ($O(1)$) canlı durum matrisi.
* **Pasif Arşiv (Ham Metin Deposu):** Geçmiş konuşmaların veya dokümanların dışında tutulduğu, normal şartlarda hiçbir token/dikkat hesaplaması harcamayan ucuz metin kaydı. Model yalnızca ihtiyaç duyduğunda ilgili kısmı buradan okuyup devam eder.

### Karar 3: Alt-Sembolik Geri Çağırma ("Dilimin Ucunda" Refleksi)
Modelin unuttuğu bir detayı gidip araştırması, dışsal bir araç çağrısına (*tool calling / JSON üretimi*) **bırakılmayacaktır**. Araç çağrıları prompt'a bağımlı ve kırılgandır; model neyi bilmediğini içsel olarak hissetmelidir.

* **Statik ve Dinamik LoRA Görev Dağılımı:**
  * **Kalıcı (Meta) LoRA:** Modele dinamik hafıza matrisini nasıl kullanacağını ve bir bilgi eksik olduğunda "arama ihtiyacını" nasıl hissedeceğini kalıcı bir refleks olarak öğretir.
  * **Dinamik LoRA (DCM):** O anki konuşmanın canlı durumunu ve geçmiş konuların izlerini taşır.
* **Epistemik İşaretçiler (Gölge Kayıtlar):** Düşük ranklı matrise sığmayacak kadar yüksek entropili veriler (uzun kod blokları, loglar, spesifik tablolar) geldiğinde, *Memory Writer* detayı siler ancak $A$ matrisine konunun imzasını yazar; $B$ projeksiyonunu ise cevaba değil, modelin içsel **"eksik detay / geri çağırma"** alt uzayına yönlendirir. Model cevabı unutur ama *cevabın geçmişte var olduğunu* hatırlar.
* **Latent Recall Gate (Alt-Sembolik Kapı):** Model daha metin üretmeden, *forward pass* esnasında $z = A x$ ara aktivasyonundaki rezonans üzerinden içsel bir geri çağırma kapısını ateşler. Gizli durumdan (*hidden state*) üretilen sorguyla pasif arşivden ilgili parça sessizce çekilir ve okunur.
* **Belirsizlik Hissinin Eğitimi (Teacher-Student KL Farkı):** Eğitim sırasında tam bağlamı gören *Teacher* model düşük entropiyle kesin cevap verirken, sıkıştırılmış matrisli *Student* yüksek KL-ıraksaması yaşıyorsa, bu fark doğrudan **"hafıza matrisinde kaybolmuş kritik bilgi"** sinyalidir. Model bu sinyali uydurmak (*halüsinasyon*) yerine içsel geri çağırma kapısını tetiklemek için kullanmayı öğrenir.

---

## 4. Açık Tasarım Soruları ve Doğrulama Hedefleri

1. **Geri Çağrılan Bilginin Akıbeti:** Model pasif arşivden unuttuğu bir detayı çekip okuduğunda, bu bilgi `Dynamic LoRA` matrisine yeniden yazılarak tazelenmeli mi, yoksa matris kapasitesini korumak için tek seferlik kullanılıp bırakılmalı mı?
2. **"Unutmanın Kazandığı" Benchmark Tasarımı:** Standart "samanlıkta iğne arama" testleri yerine; karar değişiklikleri, iptal edilen talimatlar ve bağlam zehirlenmesi içeren çok turlu görevlerde `lorLLM`'in hem bellek verimliliğinde hem de doğrulukta tam bağlamlı (*Full-Context*) modelleri geçtiğinin deneysel olarak gösterilmesi.