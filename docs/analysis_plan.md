# Analiz planı (DONDURULDU)

Sürüm: v1 · Tarih: 2026-11-22 · Git etiketi: `analiz-plani-v1`
Bu tarihten sonra yapılan her değişiklik bu dosyanın sonundaki "Plan dışı değişiklikler" bölümüne tarih ve gerekçeyle yazılır ve sonuçlarda "plan dışı" diye işaretlenir.

## 1. Soru ve hipotezler

Öğün içeriği, CGM geçmişi ve giyilebilir verilerle öğün sonrası glukoz seyri tahmin edilirken, fizik bilgili ve hiperağla kişiselleştirilmiş bir sinirsel ODE'nin saf veri güdümlü modellerden daha doğru, yeni kişilere daha iyi genellenen ve yorumlanabilir olup olmadığı sınanır.

- **H1:** Önerilen hibrit model (öğün glukoz görünüş hızı Ra + glukoz / gizli insülin etkisi minimal modeli + sinirsel düzeltme), saf veri güdümlü en iyi modele göre 60–120 dk ufuklarda daha düşük RMSE/MAE verir. Avantaj yeni kişilerde daha belirgindir.
- **H2:** Kişi özellikleri ve ilk günlerin özetinden hiperağla üretilen kişiye özgü parametreler, tek global modele ve ince ayara göre daha az veriyle daha iyi kişiselleştirme sağlar.
- **H3:** Fizik kısıtları CGMacros → BIG IDEAs (farklı kohort, Libre/Dexcom → Dexcom, Fitbit → Empatica) geçişinde genellemeyi iyileştirir.
- **H4:** Tahmin edilen kişiye özgü parametreler (insülin duyarlılığı ve glukoz etkinliği vekilleri) HbA1c, açlık glukozu ve diyabet durumu ile anlamlı ilişkilidir.

## 2. Veri ve ön işleme (kod: `src/prep_phase2.py`)

| Konu | Kural |
|---|---|
| CGM sensörü | **Birincil: Dexcom G6** (CGMacros ve BIG IDEAs ortak sensör; doğal 5 dk). Libre Pro (doğal 15 dk) duyarlılık analizinde |
| Doğal okumalar | CGMacros 1 dk serileri iki doğal okuma arasında doğrusal enterpolasyondur ve ara dakikalar bir sonraki okumayı içerir (sızıntı; bkz. 10.5281/zenodo.23526695). Yalnız doğal okumalar kullanılır: 6 saatlik bloklarda değerlerin tamsayı olduğu dakika fazı seçilir (tamsayı oranı ≥ 0,9 ve ikinci fazdan farkı ≥ 0,3) ve yalnız tamsayı değerler alınır. Dexcom blokların %99,8'i, Libre %96,9'u çözüldü |
| Izgara | 5 dk. Her gözlem ölçüldüğü andan **sonraki** ızgara zamanına (tavan) yazılır |
| Kısa boşluklar | Yalnız girdi geçmişinde ve iki ucu da t0'dan önce olan boşluklarda ≤ 20 dk doğrusal enterpolasyon. Hedefler asla doldurulmaz; eksik hedef maskelenir |
| Isınma | Dexcom'un ilk 2 saati ham dosyalarda zaten yok (ilk okuma takılmadan ~2 saat sonra). Ek dışlama yapılmaz; geçmiş penceresi eksikse pencere uygun sayılmaz |
| HR / aktivite | (t−5, t] aralığında toplanıp t'ye yazılır. CGMacros: Fitbit HR ortalaması ve aktivite kalorisi toplamı (44/45 kişide var). BIG IDEAs: E4 HR ve ENMO. METs/Intensity/Steps kişiler arasında tutarsız olduğu için kullanılmaz |
| Öğün makroları | kcal, karbonhidrat, protein, yağ, lif (g). QC: lif > karbonhidrat → lif eksik sayılır; enerji uyumsuzluğu (makrolar tam, kcal > 100 ve |4C+4P+9Y − kcal| / kcal > 0,5) veya uç değer (C > 300, Y > 200, P > 200 g, kcal > 2500) → öğün "qc_bad" |
| Öğün birleştirme | Bir grubun ilk öğününden itibaren 30 dk içinde gelen öğünler birleştirilir (makrolar toplanır, zaman = ilk öğün). BIG IDEAs'ta aynı başlangıç zamanlı kalemler zaten tek olaydır |
| Pencere | Tahmin anı t0 = öğün zamanının tavanı. Girdi: t0−180…t0 (37 nokta). Hedef: t0+5…t0+120 (24 nokta) |
| Birincil analize uygunluk | t0'da gözlem var; geçmiş tam (doldurma sonrası) ve ≥ %80 gözlemli; öğün qc_bad değil; t0 sonrası 120 dk içinde başka öğün yok; hedeflerin ≥ %50'si gözlemli |
| Gelecek bilgisi | t0'dan sonraki hiçbir glukoz, HR, aktivite ya da öğün bilgisi girdi değildir. iAUC ve tepe değeri yalnız değerlendirme etiketidir |
| Normalizasyon | Yalnız eğitim katının istatistikleriyle (her dış kat için ayrı) |

Ortaya çıkan veri: CGMacros 1.609 birleşik öğün → **1.338 uygun pencere** (45 kişi; kişi başı medyan 31). BIG IDEAs 651 → **391 uygun pencere** (15 kişi; 015'te CGM ile örtüşen uygun öğün yok).

## 3. Bölme protokolleri

| Senaryo | Tanım |
|---|---|
| **S1: Yeni kişiler (birincil)** | CGMacros, kişi düzeyinde 5 kat `StratifiedGroupKFold` (diyabet grubuna göre tabakalı, tohum 0; `configs/folds_cgmacros.json`). Test kişisinin hiçbir verisi eğitimde ve ayarda kullanılmaz. Hiperağ yalnız statik özellikleri alır (yaş, cinsiyet, BMI) |
| **S2: Kişiselleştirme** | S1 katları korunur. Test kişisinin ilk N gününün (N ∈ {0, 1, 2, 3}; birincil N = 3) CGM ve öğün verisi kişiselleştirme için kullanılabilir. Değerlendirme yalnız gün ≥ 3 olan pencerelerde yapılır (964 pencere); böylece bütün N değerleri aynı test kümesinde karşılaştırılır |
| **S3: Dış doğrulama** | Bütün CGMacros uygun pencereleriyle eğitim, BIG IDEAs'ın 391 penceresinde test. Ortak öznitelik kümesi kullanılır: CGM geçmişi, makrolar (eksiklik göstergeleriyle), HR geçmişi, günün saati. Aktivite (Fitbit kcal ile E4 ENMO karşılaştırılamaz) ve BIG IDEAs'ta bulunmayan statik özellikler (yaş, BMI) dışarıda kalır; hiperağ statik girdisi yalnız cinsiyettir. S3 ayrıca BIG IDEAs ilk 3 günüyle kişiselleştirilmiş varyantla da raporlanır |
| Ayar (hiperparametre) | Her dış katın eğitim kişilerinden %20'si (kişi düzeyinde, tohum sabit) iç doğrulama. **Her model için en çok 20 yapılandırma** (rastgele arama veya eşdeğer bütçeli Bayesçi arama). Test katına ayar sırasında bakılmaz |
| Tohumlar | Sinir ağı modelleri 3 tohumla (0, 1, 2) eğitilir; ortalama tahmin raporlanır, tohum varyansı ek tabloda |

## 4. Modeller

Temel modeller (Phase 3): kalıcılık (son değer), doğrusal ekstrapolasyon (son 30 dk eğim), ARIMA / ARIMAX (karbonhidrat girdili; pencere içi geçmişe uydurma), XGBoost (gecikmeli glukoz + makrolar + HR/aktivite özetleri + günün saati; ufuk başına ayrı model), LSTM/GRU, TCN, PatchTST benzeri Transformer (24 noktalı çok çıktılı), yalnız fizyolojik model (her kişiye ayrı uydurulan Dalla Man türü Ra + Bergman türü minimal model, gizli insülin; S1'de popülasyon parametreleri, S2'de ilk 3 günle uydurma).

Phase 1'den yeniden uygulanacaklar (gerekçe `docs/faz_1_rapor.md`):
1. Sızıntısız CGMacros benchmark protokolündeki gradyan artırma ve yalnız CGM doğrusal modeli (10.5281/zenodo.23526695).
2. Bağlamla modüle edilen fizik rehberli artık sinirsel ODE (10.1109/jiot.2026.3729825), insülin girdisi olmadan uyarlanmış hali: aynı fizik çekirdeği, bağlam ağı parametre bozar, hiperağ yok.
3. Neighbor Fusion Personalization (10.36922/aih026270074): H2 için model-bağımsız kişiselleştirme rakibi.

Önerilen model (Phase 4): fizik çekirdeği (G, X ve iki bölmeli bağırsak Q1, Q2; makro bileşime bağlı Ra), pozitif kısıtlı parametreler, sinirsel düzeltme terimi (HR, aktivite, günün saati, makro bileşimi), PINN kayıpları (veri + ODE kalıntısı + fizyolojik sınırlar), hiperağ (kişi özellikleri ± ilk günlerin özeti → ODE parametreleri ve düzeltme ağının bir kısmı). `torchdiffeq`, sabit adımlı RK4 (1 dk iç adım); ayrıntılar Phase 4 raporunda. İsteğe bağlı: KAN düzeltme terimi. Belirsizlik: S1'de iç doğrulama artıklarıyla bölünmüş uyumlu (split conformal) aralıklar, %80 ve %95.

## 5. Uç noktalar

- **Birincil uç nokta:** S1'de, CGMacros Dexcom doğal okumalarına göre **t0 + 60 dk'da RMSE (mg/dL)**. Bütün katların test pencereleri havuzlanarak hesaplanır.
- **İkincil:**
  - 30 / 90 / 120 dk RMSE; her ufukta MAE ve MARD
  - Clarke ve Parkes (tip 1 ızgarası) bölge yüzdeleri (A, A+B)
  - Hiperglisemi (>180 mg/dL) ve hipoglisemi (<70 mg/dL) olay tespiti: 120 dk içinde eşiğin aşılması; duyarlılık ve yanlış alarm oranı
  - Zaman gecikmesi: tahmin eğrisini gerçek eğriye en çok yaklaştıran 0–30 dk kaydırma
  - G2: iAUC (0–120 dk, t0 değerine göre artış alanı) ve tepe değeri hatası; Pearson ve Spearman r
  - S2 ve S3'te aynı metrikler

## 6. İstatistik

- %95 güven aralıkları: kişi düzeyinde bootstrap (2.000 yeniden örnekleme; kişiler yerine koyarak çekilir, pencereleriyle birlikte).
- Karşılaştırma: kişi başı RMSE'ler üzerinde eşleştirilmiş Wilcoxon işaretli sıra testi. Önerilen model × her temel model, birincil uç noktada; Holm düzeltmesi.
- H1 desteklenmiş sayılır: önerilen model, saf veri güdümlü en iyi modele göre 60 dk RMSE'de Holm düzeltmeli p < 0,05 ile daha iyi **ve** havuzlanmış fark için bootstrap %95 GA sıfırı içermez. 90 ve 120 dk ikincil olarak aynı testle raporlanır.
- H2: S2'de (N = 3) hiperağ ile global, ince ayar ve NFP karşılaştırması (Wilcoxon + Holm); N = 0…3 öğrenme eğrisi.
- H3: S3'te önerilen model ile fizik terimsiz eşdeğeri ve en iyi saf veri güdümlü model arasındaki 60 dk RMSE farkı (BIG IDEAs kişileri üzerinde Wilcoxon + bootstrap GA).
- H4: Kişi başına tahmin edilen parametreler (S1'de kişi test katındayken üretilen değerler) ile HbA1c, açlık glukozu ve açlık insülini arasında Spearman ρ; gruplar arası Kruskal-Wallis; bütün parametre × klinik testlere Holm. HbA1c hiperağ girdisi olarak yalnız ayrı işaretlenmiş deneyde kullanılır; H4 analizi HbA1c girdisi kullanılmayan modelden yapılır.

## 7. Ablasyonlar (S1, 60 dk RMSE)

Fizik kaybı yok; sinirsel düzeltme yok (yalnız ODE); hiperağ yok (global parametreler); kişi özellikleri yok; aktivite girdisi yok.

## 8. Duyarlılık analizleri

1. Libre sensörü (doğal 15 dk; geçmiş t0'a en yakın doğal okumayla hizalanır, hedefler 15 dk'nın katlarında).
2. Diyabet alt grupları (sağlıklı / prediyabet / T2D).
3. Kişiselleştirme gün sayısı N = 0, 1, 2, 3.
4. Öğün birleştirme kuralı: birleştirme yok / 30 dk (birincil) / 60 dk.
5. 120 dk içinde başka öğün gelen pencerelerin dahil edilmesi (gelecek öğün bilgisi verilmeden).

## 9. Raporlama

TRIPOD+AI. Bütün deneyler `experiments/log.csv` dosyasına işlenir. Olumsuz sonuçlar raporlanır.

## Plan dışı değişiklikler

Aşağıdakilerin hepsi önerilen modelin test sonuçları görülmeden yapıldı.

1. **2026-11-22: ODE çözücü.** Plan, `torchdiffeq` ile 1 dk adımlı RK4 öngörüyordu. Bunun yerine kendi yazdığımız sabit adımlı RK4, 2,5 dk adımla kullanılıyor. Gerekçe işlemci süresi. 1 dk adımla karşılaştırınca fark ortalama 0,6 mg/dL; bu denetim Phase 4 raporunda belgelenecek.
2. **2026-11-22: S3 ortak öznitelik kümesinde HR.** Hibrit model ve varyantlarında S3 için aktiviteyle birlikte HR girdisi de yanlışlıkla kapanıyordu. Plan HR'nin ortak kümede olmasını istediği için HR geri açıldı; aktivite kapalı kalıyor. Hibrit modelin S3 hesapları bu düzeltmeyle çalıştırılacak.
3. **2026-11-22: Bağlam özetinde bir-dışarıda (leave-one-out) hesap.** Eğitim kişilerinde ilk 3 güne düşen pencereler, bağlam özeti üzerinden kendi sonuçlarını görebiliyordu. Bu test sızıntısı değil, ama eğitimde öz-sızıntı. Artık her pencerenin özeti kendisi hariç hesaplanıyor. Değerlendirme pencereleri (gün ≥ 3) bundan etkilenmiyor.
4. **2026-11-22: Holm ailesi.** Birincil uç nokta testlerinde Holm düzeltmesi yalnız "önerilen model × temel modeller" ailesine uygulanıyor. Ablasyonlar ve HbA1c deneyi ayrı ve betimleyici bir aile olarak raporlanıyor. Bu, planın "önerilen × her temel model" ifadesini netleştiriyor.
5. **2026-11-22: H3 için bootstrap güven aralığı ve H2 testleri.** Bu analizler plandaki tanımıyla `src/evaluate.py` betiğine eklendi. Planın içeriği değişmedi; yalnız uygulandı.
6. **2026-11-22: XGBoost.** Plandaki ufuk başına ayrı model yerine tek bir çok çıktılı model kullanıldı. Gerekçe işlemci süresi.
7. **Uygulama notları:**
   - Sinir ağı temel modellerinde yalnız LSTM kullanıldı, GRU denenmedi.
   - Sinir ağı tabanlı modeller (hibrit dahil) iç eğitim bölümünde iç doğrulamayla erken durdurularak eğitiliyor; bütün eğitim verisiyle yeniden eğitilmiyor.
   - Hibrit model kat başına 6 yapılandırmayla ayarlandı (plan en fazla 20'ye izin veriyor).
   - Ablasyonlar tam modelin her kat için seçilen yapılandırmasını tek tohumla kullanıyor.
   - Rakip IoT-J 2026 yöntemi yalnız makalenin özetinden yeniden uygulandı.
8. **2026-11-23: Duyarlılık analizlerinin uygulanması (§8.1, 8.4, 8.5).**
   - İşlemci süresi nedeniyle yeniden ayar yapılmadı. CatBoost ve önerilen model, birincil analizde her kat için seçilen yapılandırmayla yeniden eğitildi. Önerilen model tek tohumla eğitildi (birincilde 3).
   - Libre hizalaması: t0'da Libre okuması yoksa, t0'dan en çok 10 dk önceki doğal okuma t0'a taşındı (LOCF). Ufuklar bu okumanın zamanına göre ölçüldü. Geçmişin başında en çok 10 dk boşluk geriye doldurmayla kapatıldı. Uygunluk: geçmişte ≥ %80 / 3 gözlem (15 dk örnekleme), öteki birincil kurallar aynı.
   - Öğün birleştirme varyantlarında (0 ve 60 dk) pencereler yeniden üretildi, katlar yeniden oluşturulmadı (aynı kişiler, aynı katlar).
   - Bu değişikliklerin hepsi duyarlılık sonuçları görülmeden yapıldı.
9. **2026-11-23: Eksik kalan iki plan maddesi.**
   - §6'daki 90 ve 120 dk ikincil H1 testleri ilk değerlendirmede yoktu. Birincil sonuçlar görüldükten sonra `evaluate.py`'ye eklendi (`results/phase5/s1_tests_h90_h120.csv`). Hiçbir model değişmedi; yalnız planlanan test uygulandı.
   - §3'teki tohum varyansı tablosu yalnız sinir ağı temel modelleri için var (`experiments/log.csv`, `seed_std`). Hibrit modellerde tohum başına sonuç kaydedilmedi.
10. **2026-11-23: S4, ikinci dış doğrulama (ShanghaiT2DM). Plan dışı ek analiz.**
    Bu ek, birincil, S2, S3 ve duyarlılık sonuçları bilindikten sonra, dış kohortta tip 2 diyabet bulunmadığı için eklendi. Bu yüzden makalede plan dışı ek analiz olarak raporlanır. Ek, Shanghai verisinde hiçbir model çalıştırılmadan donduruldu (git etiketi `analiz-plani-s4-v1`). Dondurmadan önce verinin yalnız biçimine bakıldı: dosya ve sütun yapısı, öğün ve insülin kaydı sayıları, yiyecek adlarının sıklığı, birkaç ham satır. Öğün sonrası glukoz özetleri hesaplanmadı.
    - **Veri.** ShanghaiT2DM [Zhao ve ark. 2023, Sci Data 10:35; figshare 10.6084/m9.figshare.c.6310860, CC BY 4.0]. 100 tip 2 diyabetli kişi, 109 kayıt dosyası. FreeStyle Libre H, 15 dk. `data/external/shanghai/` altında; MD5 resmî kayıtla doğrulandı.
    - **Eğitim.**
      - Bütün CGMacros kişileri (45) kullanılır, CGMacros **Libre** pencereleriyle. Libre hizalama ve uygunluk kuralları §8 madde 8'deki gibidir. Gerekçe: aynı üretici, aynı 15 dk örnekleme.
      - Öznitelikler: CGM geçmişi, makrolar (eksiklik göstergeleriyle), günün saati, önceki öğün özellikleri ve statik yaş, cinsiyet, BMI. HR ve aktivite yok, çünkü Shanghai'de bulunmuyor.
      - Ayar, S3'teki gibi yalnız CGMacros'un kişi düzeyindeki iç bölmesinde yapılır (tohum 0). Bütçeler aynı: hibrit 6, ağaç ve ridge 20, LSTM 20 yapılandırma. Hibrit ve LSTM 3 tohumla eğitilir. Shanghai verisi ayarda hiç kullanılmaz.
    - **Modeller** (Holm ailesi: önerilen × 8 model):
      - kalıcılık, doğrusal ekstrapolasyon, yalnız CGM ridge, XGBoost, CatBoost;
      - LSTM;
      - yalnız fizyolojik model (popülasyon);
      - fizik terimsiz eşdeğer (neural_ode).
      - Önerilen model `full` varyantıdır. ARIMA/ARIMAX işlemci süresi nedeniyle dışarıda kalır.
    - **Pencereler.** Kurallar CGMacros Libre ile aynıdır:
      - Her "Dietary intake" satırı bir yeme olayıdır ve zamanı satırın zaman damgasıdır.
      - 30 dk içindeki olaylar birleştirilir. t0, olay zamanının 5 dk ızgarada yukarı yuvarlanmasıdır. Okumalar bir sonraki ızgara noktasına yazılır.
      - Geçmiş 180 dk'dır. ≤ 20 dk boşluklar yalnız geçmiş içinde doğrusal doldurulur. Son okuma en çok 10 dk ise t0'a taşınır (LOCF). Ufuklar bu okumanın zamanına göre ölçülür.
      - Uygunluk: 120 dk içinde başka öğün yok, hedefte ≥ 4 doğal okuma var, geçmişte ≥ %80 / 3 gözlem var.
      - Kayıt dosyası pencere birimidir; istatistik birimi kişidir (hasta numarası). Gün indeksi her kaydın ilk okumasından sayılır.
    - **Makrolar.**
      - Her kalem (ad + gram; ml = g kabul edilir) sıralı anahtar kelime kurallarıyla tek bir FNDDS besinine eşlenir. FNDDS: USDA FoodData Central, survey food CSV 2024-10-31.
      - Besin değerleri FDC dosyasından otomatik okunur: enerji, karbonhidrat, protein, yağ, lif. Kurallar `configs/shanghai_food_rules.csv`, kod `src/prep_shanghai.py`.
      - Öğün makroları kalemlerin toplamıdır. Öğün "tam" sayılır, eğer bütün kalemlerin gramı varsa, bütün kalemler eşlenmişse ve "data not available" kalemi yoksa.
      - Eşleme kuralları Shanghai'de hiçbir model çalıştırılmadan ve öğün sonrası glukoza bakılmadan tamamlanır ve commit edilir. Kapsama oranı raporlanır.
    - **Kitleler.**
      - **Birincil (S4):** insülin kullanmayan kişiler. Özet tablodaki "Hypoglycemic Agents" alanında insülin olmamalı ve kişinin hiçbir dosyasında insülin kaydı (s.c., CSII, i.v.) bulunmamalı. Bu kişilerin tam makrolu, uygun pencereleri kullanılır.
      - **İkincil (S4-ins):** insülin kullanan kişilerin tam makrolu, uygun pencereleri. Modelde dışarıdan insülin girdisi olmadığı için zorlayıcı bir testtir; ayrı Holm ailesi.
      - **İkincil (S4-all):** bütün kişilerin uygun pencereleri, eksik makrolu öğünler dahil. Eksik makro, eksiklik göstergesiyle girer.
    - **Uç noktalar ve testler.**
      - Birincil: t0 okuması + 60 dk'da RMSE. İkincil: 30, 90 ve 120 dk'da RMSE ve MAE.
      - Kişi başı RMSE üzerinde Wilcoxon testi, Holm düzeltmesi ve kişi düzeyinde bootstrap %95 GA (2.000 tekrar).
      - H3 ölçütü S4'e aynen uygulanır. Karşılaştırma önerilen modelle (a) fizik terimsiz eşdeğeri ve (b) birincil analizin en iyi veri güdümlü modeli CatBoost arasındadır. "En iyi model" S4 sonuçlarına bakılarak seçilmez.
    - **H4 tekrarı (S4-H4).**
      - Birincil kitlede kişi başı parametre medyanları (soğuk başlangıç) kullanılır. Bunlar HbA1c (mmol/mol → %: /10,929 + 2,15), açlık plazma glukozu, açlık insülini ve açlık C-peptidi ile karşılaştırılır.
      - Spearman ρ hesaplanır; 6 parametre × 4 değişken = 24 test, Holm düzeltmeli.
      - Not: hiperağ girdisi yalnız yaş, cinsiyet ve BMI'dir, klinik değişkenler girdi değildir.
    - **Bilinen sınırlar.** Yeme zamanı CGM okuma satırlarına bağlanmış görünüyor; gerçek zamanla farkı doğrulanamadı. Kayıtların bir kısmı hastanede toplanmış olabilir: CSII ve i.v. insülin kayıtları bunu düşündürüyor, ama makalede açıkça yazmıyor. Akarboz gibi öğünle alınan ilaçlar modellenmedi. Beslenme biçimi CGMacros'tan çok farklı.
11. **2026-11-23 (S4 değerlendirmesi çalıştırılmadan ve hiçbir S4 sonucuna bakılmadan): S4'e betimleyici rakip eklendi.**
    - **Model:** bağlamla modüle edilen fizik rehberli sinirsel ODE (`ctxmod`, 10.1109/jiot.2026.3729825'in özetinden yeniden uygulandı).
    - **Gerekçe:** S1'de sayısal olarak önerilen modelden iyi çıkan ve yayımlanmış en yakın hibrit mimari bu. Kullanıcının isteği üzerine, iyi görünen rakiplerin dış veride de sınanması için eklendi.
    - **Eğitim:** S4 hibritleriyle aynı (CGMacros Libre, 6 yapılandırma, 3 tohum, statik yaş/cinsiyet/BMI, HR yok).
    - **Raporlama:** Holm ailesine (önerilen × 8 model) **girmez**. Önerilen modelle karşılaştırması ayrı, düzeltmesiz ve betimleyici raporlanır; bootstrap GA da verilir.
