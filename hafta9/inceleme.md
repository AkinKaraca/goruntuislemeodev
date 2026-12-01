# Hafta 9 uygulama sonuçları

## BMP boyutu ve 8K süre ölçümü

1000 × 1000 aynı görüntü, 24 bit renkli BMP ve 8 bit gri BMP olarak karşılaştırıldı. Renkli dosya **3.000.054 bayt**, gri dosya **1.001.078 bayt** çıktı. Bir milyon pikselin ham verisi sırasıyla 3.000.000 ve 1.000.000 bayttır. Her iki dosyada 54 bayt BMP başlığı vardır. Gri dosya ayrıca 256 girişli, 1.024 baytlık bir gri renk tablosu taşır. İki satır genişliği de 4 baytın katı olduğu için dolgu gerekmedi. Gri dosya bu örnekte %66,63 küçüldü. [Boyut ölçümleri](sonuclar/görev2_olcum.txt) · [BMP depolama biçimi](https://learn.microsoft.com/en-us/windows/win32/gdi/bitmap-storage)

UHD 8K örneği **7680 × 4320** boyutunda ve üç kanallıdır. OpenCV ile açıldıktan sonra 99.532.800 kanal değeri aşağı yuvarlanan tamsayı bölmesiyle ikiye bölündü. Bir ısınma çalıştırmasından sonraki yedi `perf_counter_ns` ölçümünün ortancası **27.690.100 ns**, yani **27,690 ms** oldu. Dosya açma, kaydetme ve çıktı dizisini ayırma süreleri ölçümden ayrı tutuldu. Her iki BMP de 99.532.854 bayt. Piksel değerleri azalsa da çözünürlük ve bit derinliği aynı kaldı. [Süre ölçümleri](sonuclar/görev3_dosyalar/sure_olcumu.txt)

## Renk dönüşümü ve ten örneği

Dört renk uzayının bileşen dizileri ayrı BMP dosyalarına yazıldı. Bu dosyalar OpenCV ile yeniden okunduğunda pikselin üç sayısal alanı HSV, HSI, YUV veya CIE Lab bileşenlerini içerir. Standart bir BMP görüntüleyici bu alanları ekran rengi olarak gösterir. Bileşenleri ayrı ayrı incelemek için gri tonlu önizleme kullanıldı. [Renk uzayı önizlemesi](sonuclar/görev4.png) · [Kanal kodları](sonuclar/görev4_dosyalar/kanal_kodlari.txt)

Portredeki 307.200 pikselden RGB 59.500, YCbCr 55.746 ve HSV 58.667 pikseli ten adayı olarak seçti. Üç panelde de maskenin dışı `(255, 0, 0)` RGB ile gösterildi. Kalan adayların bir kısmı tenle benzer renge sahip nesnelerden gelebilir. Bu sayıların yorumlanmasında ışık ve beyaz dengesi etkisi dikkate alınmalıdır. [Ten maskelerinin görsel karşılaştırması](sonuclar/görev5.png)

## Hareketli bölgede ten

Ardışık kareler griye çevrilip yumuşatıldı. Mutlak farkı 24 gri düzeyini aşan piksellerin sayısı, morfolojik temizlikten sonra en az karenin %0,4’ü olduğunda hareket kabul edildi. YCbCr ten eşikleri sadece hareket bileşenlerinin sınırlayıcı kutularında hesaplandı. Kutu içinde kalan ten adayları hareket maskesiyle kesiştirildi. Arka plan koyulaştırıldı ve hareketli ten adayları yeşil gösterildi.

Paket içindeki 56 karelik sentetik videoda 44 karede hareket bulundu. Seçilen 32. karede 1.537 hareket pikselinin 1.525’i ten adayıydı. Sabit duran aynı renkli örnek blok arka planda kaldı. Web kamerası için varsayılan aygıt `0` kullanılır. Bu çalıştırmada doğrulama paket içindeki örnek AVI ile yapıldı. [Örnek kare](sonuclar/görev6.png) · [İşaretli video](sonuclar/görev6_isaretli.avi)

`hafta9` klasöründe OpenCV görüntü penceresini veya webcam uygulamasını açmak için ilgili betik kullanılabilir.

```powershell
python -m pip install numpy opencv-python matplotlib
python "görev2.py" --goster
python "görev6.py"
python "görev6.py" --video "ornekler/hareket_ornegi.avi" --ekransiz
```

[Trafik işareti deneyi](görev7.md) · [Renk uzayları araştırması](görev1.md)
