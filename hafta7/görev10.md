# Low-pass, high-pass, band-pass ve band-reject sonuçları

Orijinal görüntüye ve aynı görüntünün Gauss ve tuz-biber gürültülü kopyalarına dört dairesel frekans maskesi uygulandı. Low-pass 0,16 çevrim/piksel ve altını, high-pass bunun tamamlayıcısını geçirir. Band-pass 0,10–0,26 aralığını, band-reject bu aralığın dışını geçirir. Maskelenen 2B DFT katsayılarından ters DFT ile görüntüler üretildi. [Filtre maskeleri](sonuclar/görev10_maskeler.png) · [Görüntü karşılaştırması](sonuclar/görev10.png)

- **Low-pass** küçük ve hızlı değişimleri bastırdı. Tuz-biber gürültüsünde komşu piksel farkı 33,34’ten 10,58’e, temiz referansa göre RMSE 48,09’dan 26,77’ye indi. Gauss örneğinde görüntü daha düzgün göründü, fakat ideal kesim ayrıntıları da azalttığı için RMSE 20,30’dan 22,62’ye çıktı.
- **High-pass** genel tonları kaldırdı, keskin kenarları ve yüksek frekanslı gürültüyü görünür kıldı. Tuz-biber örneğinde komşu piksel farkı 35,38’e ulaştı. Kenar incelemesinde kullanışlı bir gösterim elde edildi.
- **Band-pass** yalnız orta frekanslardaki geçişleri bıraktı. Geniş parlaklık değişimleri ve en hızlı titreşimler bastırıldı. Örneğin Gauss gürültülü görüntüde ortalama komşu farkı 12,76 oldu.
- **Band-reject** orta frekansları çıkardı ve yüksek frekansları korudu. Bu yüzden tuz-biber gürültüsünün bir bölümü görünür kaldı ve bu örnekte RMSE 50,10 oldu. Keskin frekans maskelerinin kenarların çevresinde oluşturduğu salınımlar bazı panellerde görülebiliyor.

Low-pass ve band-reject maskeleri DC katsayısını geçirdiği için her girdinin ortalama parlaklığı korundu. Örneğin orijinalin ortalaması her iki çıkışta da 77,02 idi. High-pass ve band-pass DC’yi çıkardığı için ortalamaları sıfıra yakındı. Bu iki imzalı çıktı görselde 128 gri düzeyi çevresinde gösterildi. Sayısal ölçümler, görüntüleme kaydırması veya kırpması uygulanmadan önce yapıldı. [Tam ölçüm tablosu](sonuclar/görev10_olcumler.csv)
