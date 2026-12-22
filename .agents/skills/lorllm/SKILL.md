---
name: lorllm
description: >-
  Use this skill whenever designing, auditing, running, or interpreting any
  experiment, training run, benchmark, or architecture review in the lorLLM
  (Dynamic Context Matrix / Dual-LoRA / parametric memory) repository. Enforces
  objective, fair, forward-looking evaluation standards and flags unfair or
  sabotaging test proposals from any agent or LLM.
---

# lorLLM Bilimsel Test, Adalet ve İlerleme Protokolü

Bu proje kapsamında (Dynamic Context Matrix / Çift LoRA / parametrik hafıza araştırması) yapılan **her deney, eğitim planı, kıyaslama ve inceleme** aşağıdaki kurallara tabidir.

## 1. Altın Kural: Adil Test Olmadan Çöpe Atmak Yasaktır

- Mantıken ve bilimsel olarak mümkün olan bir mimari fikri, **testin gerçekten adil yapıldığından emin olmadan** iptal etmek veya `"NO-GO / rafa kaldıralım"` kararı vermek **yasaktır**.
- **Haksız Kıyaslama Yasağı:** Eğitilmemiş, yarım kurulmuş veya kullanıcının önerdiği mimariyi temsil etmeyen zayıf bir prototipi, o problem için yıllardır optimize edilmiş/hazır verili en güçlü rakibin karşısına koyup aradaki 10 puanlık fark yüzünden fikri çöpe atmak **kesinlikle yasaktır**.
- Bir fikrin çalışmadığını iddia edebilmek için önce **o fikrin kendi doğru mimarisi ve doğru eğitimi** kurulmuş olmalıdır.

## 2. Her Testten Önce ve Sonra Zorunlu 3 Soru Kapısı (Bağımsız Opus Denetimi)

- **Öz-denetim (kendi kendini puanlama) YASAKTIR.** Deneyi kuran ve çalıştıran ana ajan, körlük riski yüzünden bu 3 soruyu kendi kendine yanıtlayıp onay veremez.
- Her deneyin ardından **bağımsız denetçi olarak Claude Opus (`claudeAgent` / `claude-opus-5-6`)** `delegate_task` ile çağrılır; ham kod, ham log ve JSON telemetrisini sıfırdan okuyarak gizli hataları (erken durdurma, ağırlık sıkışması, sızıntı, haksız rakip, kayıp sulanması vb.) tarar ve aşağıdaki 3 soruyu sade Türkçe ile, Ortak Sözlük terimlerini kullanarak doğrudan kullanıcı için yanıtlar:

1. **BU TEST BİZİ BİR YERE GÖTÜRDÜ MÜ / GÖTÜRECEK Mİ?**
   - Bu test mimariyi iyileştirecek somut bir yol gösteriyor mu, yoksa sadece projeyi durdurma/yavaşlatma gerekçesi mi üretiyor?
2. **BU TEST NEYE CEVAP VERDİ / VERECEK?**
   - Test edilen gerçek mekanizma nedir? *(Ör. yeni bir konuya sıfırdan adaptasyon, ikinci konuya geçiş, eski konuya geri dönüldüğünde unutmama, bellek konsolidasyonu.)*
3. **BU TEST ADİL MİYDİ?**
   - Yarışan tüm taraflar aynı veri havuzuna, aynı hazırlık seviyesine ve aynı bilgi şartlarına mı sahip?
   - Eğitim gerçekten tamamlanmış mı, yoksa erken durdurma / dar sınır / eksik eğitim gibi gizli bir körlük mü var?
   - Rakip lehine gizli etiket (oracle), önceden doldurulmuş hazır avantaj veya bizim mimarimiz aleyhine yanlış görev yapısı var mı?

## 3. Sabotaj ve Haksız Değerlendirme İhbar Kuralı

- Gerek kendi önerimizde, gerekse herhangi bir başka LLM veya inceleme ajanının (subagent/reviewer) çıktısında:
  - Yukarıdaki 3 sorudan birinin cevabı yoksa,
  - Kullanıcının istediği mimari kurulmadan başka bir zayıf vekil (strawman) üzerinden iptal kararı veriliyorsa,
  - Kullanıcının onayı olmadan test ortasında yeni/gizli avantajlı rakipler ekleniyorsa,
  **derhal durulur, bu durum açıkça işaretlenir ve kullanıcıya bildirilir.**

## 4. Test Öncesi Şeffaflık ve Onay

- Hiçbir yeni kıyaslama kullanıcıya önceden sade dille özetlenmeden başlatılmaz:
  1. **Test ortamı ve akış:** Neyi, hangi sırayla (ör. *Konu A adaptasyon → Konu B geçiş → Konu A geri dönüş*) ölçüyoruz?
  2. **Masadaki rakipler:** Hangi taraflar yarışıyor ve her biri tam olarak hangi girdiyi görüyor?
  3. **Başarı / Öğrenme kriteri:** Sonuç ne çıkarsa bir sonraki adıma nasıl geçeceğiz?
- Kullanıcı açıkça onay vermeden yeni rakip türü veya beklenmedik kural değişikliği yapılmaz.

## 5. Doğru Eğitim ve Değerlendirme Prensibi

- Hafıza sistemleri önce **düzgün eğitimle** (doğru amaç fonksiyonu, doğru veri dağılımı, yeterli ve temiz eğitim ortamı — ör. Colab / GPU üzerinde planlı eğitim) ayağa kaldırılır.
- Gerçekçi değerlendirme: Modelin önce **yeni bir konuya adaptasyonu**, ardından **ikinci yeni konuya geçişi**, ardından **eski konu üzerinde tekrar sınanması** esas alınır.

## 6. Ortak İsimlendirme ve Anlaşılmış Sözlük Kuralı (Kafadan İsim/Kısaltma Yasağı)

- Herhangi bir yeni olguya, yönteme, parçaya veya fikre **kendi kafandan isim, İngilizce jargon veya kısaltma (ör. SGD, ShadowBridge, Backbone, Residual, MMR vb.) takmak YASAKTIR.**
- Yeni bir kavram/parça ortaya çıktığında:
  1. Önce onun **tam olarak ne iş yaptığını** gündelik, sade Türkçe ile anlatırsın.
  2. Birlikte vereceğimiz **ortak bir isim önerir**, kullanıcının onayını (veya kendi seçtiği ismi) alırsın.
  3. Anlaşılan ismi aşağıdaki **Ortak Sözlük** tablosuna işlersin ve bundan sonraki tüm konuşmalarda, raporlarda ve planlarda **yalnızca o anlaşılan ismi** kullanırsın.
- Başka bir ajan veya inceleyici (Fable, Astra vb.) teknik bir kısaltma kullanırsa, kullanıcıya aktarırken onu **bizim ortak sözlüğümüzdeki karşılığına** çevirerek aktarırsın.

### Ortak Sözlük (Kullanıcıyla Anlaşılmış İsimler)

| Anlaşılan İsim | Ne İş Yapar? |
|---|---|
| **Hızlı Hafıza** | Yeni örnekleri normal eğitim yapmadan, tek hamlede hafızaya yazan parça *(2048 fikrinin yeri)* |
| **Uzman Matrisler** | Her konunun / projenin bilgisini ayrı ayrı tutan kalıcı hafıza matrisleri |
| **Router** | Soru geldiğinde hangi Uzman Matris’i veya Hızlı Hafıza’yı devreye alacağını seçen yönlendirici |
| **ShadowBridge** | Hızlı Hafıza’da biriken bilgiyi kesintisiz şekilde ilgili Uzman Matris’e aktaran otomatik geçirici |
| **RAG** | Bilgiyi ağırlığa yazmak yerine eski örnekleri sorunun içine metin olarak yapıştıran rakip yöntem |
| **Normal İnce Ayar** | Yazıcı olmadan, örnekleri tekrar tekrar okuyup hatayı düzelterek yapılan klasik eğitim *(eski notlarda SGD diye geçen)* |
| **Ortak kod kalıbı** | Tüm projelerin paylaştığı temel Python kod yazma bilgisi *(hem bizim sistem hem RAG aynı temel üstünde adil yarışsın diye)* |
| **Kopyacı barajı** | Ezberlediği tek bir örneği aynen kopyalayanın aldığı taban puan *(gerçek geçme eşiğimiz %50 değil, bu barajdır)* |
