# Hough doğru ve çember dönüşümü sonuçları

Paket, doğru parçaları, ayrı merkezli çemberler ve eş merkezli çemberler içeren üç çizim kullanır. Geometrileri bilinen bu çizimler bulunan doğruların ve merkezlerin kontrol edilmesini sağlar. Kenar haritaları 3×3 Gauss yumuşatması ve Canny ile çıkarıldı.

## Doğru oylaması

Canny kenar haritasına 3×3 medyan uygulandığında `HoughLines` üç doğru, `HoughLinesP` üç doğru parçası buldu. İlk yöntemin kırmızı çizgileri görüntü boyunca uzanıyor. İkinci yöntemin turkuaz çizgileri bulunan parça uçlarında bitiyor. Medyan adımı çapraz çizginin kenarlarını kopardı. Elle Hough doğrudan Canny haritasıyla çapraz çizgiyi de buldu. [Görev 1 çıktısı](sonuclar/görev1.png) · [OpenCV Hough doğru belgeleri](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html)

Elle yazılan yöntemde sinüs ve kosinüs tabloları 0°–179° için bir kez hesaplandı. Her kenar pikseli, her açı için `ρ = x cos θ + y sin θ` ile hesaplanan bir hücreye oy verdi. 799 × 180 boyutlu matrisin en parlak tepesi 252 oyla ρ = 42 ve θ = 90° noktasında oluştu. Bu tepe üstteki yatay çizgiye karşılık geliyor. 85 oy eşiğinde, yakın tepe hücreleri elendikten sonra dört doğru çizildi. [Oylama matrisi](sonuclar/görev2_oylama.png) · [Görev 2 çıktısı](sonuclar/görev2.png)

## Çember ve ortak merkez oylaması

OpenCV `HoughCircles`, doğrudan medyan uygulanmış Canny haritasında üç çember buldu. Elle yazılan çember oylamasında, her kenar pikseli önceden hesaplanan çevre ofsetleriyle olası `(yarıçap, y, x)` hücrelerine oy verdi. 43 × 256 × 320 boyutlu hacimde 0,50 oy oranı eşiği uygulandı ve yakın adaylar elendiğinde üç çember çizildi. Bulunan merkezler örnek çizimle eşleşti. Canny, çizginin çevresindeki parlaklık geçişine tepki verdiği için bulunan yarıçaplar çizilenlerden bir piksel büyük çıktı. [OpenCV çıktısı](sonuclar/görev3.png) · [Elle Hough çıktısı](sonuclar/görev4.png) · [Üç boyutlu oylar](sonuclar/görev4_oylar.npz)

Eş merkezli yöntemde her yeni yarıçap oylanırken, aralarında en az 7 piksel bulunan yarıçapların **aynı merkez hücresindeki** iki oy oranından küçüğü ortak oy olarak alındı. Bu değer iki yarıçap dilimine de işlendi. Adaylar ortak oy hacminden seçildi. 0,45 eşikte `(97, 122)` merkezinde 19, 35 ve 49 piksel yarıçaplar bulundu. `(238, 119)` merkezindeki tek çember seçilmedi. [Eş merkezli çember çıktısı](sonuclar/görev5.png) · [Ortak oy hacmi](sonuclar/görev5_oylar.npz)

## CUDA doğrulaması

CUDA çekirdeğinde her GPU iş parçacığı bir kenar pikseli ve açı çifti için oy hesaplar. Aynı hücreye yazılan oylar atomik toplamayla birikir. NVIDIA NVRTC 12.4 ile çekirdek `compute_75` hedefi için PTX’e derlendi ve atomik toplama talimatı doğrulandı. Bu ortamda GPU çalıştırması yapılamadı. Uygun NVIDIA aygıtı ve CuPy bulunan bir sistemde `python "görev2.py" --mod cuda` komutu GPU oylamasını çalıştırır ve CPU matrisiyle bütün hücreleri karşılaştırır. [CuPy kurulum belgesi](https://docs.cupy.dev/en/stable/install.html)
