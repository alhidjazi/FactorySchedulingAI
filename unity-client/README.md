# Phase 12 — Unity fabrika oynatıcısı

Bu Unity 6000.3.27f2 projesi, Phase 11.4’teki 10×3 birleşik stres koşusunun SimPy olaylarını oynatır. Gömülü kayıt SPT ile seed 43004’ü kullanır. M3, 25. zaman biriminde J4’ün ilk hazırlığı sırasında arızalanır. Onarım 30. birimde biter ve hazırlık 32,14’te tamamlanır.

Unity Hub’da bu klasörü proje olarak aç, `Assets/Scenes/FactoryReplay.unity` sahnesini seç ve **Play** düğmesine bas. Linux derlemesinde `FactoryReplay.x86_64` dosyasını çalıştır. Derlemenin yanındaki `FactoryReplay_Data` ve paylaşılan kitaplıklar aynı klasörde kalmalı.

- **Oynat / Duraklat** ve boşluk tuşu oynatmayı kontrol eder.
- **Önceki / Sonraki** ve ok tuşları sıradaki olay veya iş geliş zamanına gider.
- Zaman çizelgesine tıklayarak veya sürükleyerek kayıt incelenebilir.
- Sağ panelde on işin durumu, operasyon ilerlemesi ve son olaylar görünür.
- Turkuaz işlem, kehribar hazırlık, mercan arıza ve onarım durumunu gösterir.

Oynatıcı, `-replay-file /yol/kayit.json` ile aynı şemadaki başka bir 10×3 kaydı açar. Kayıt içinde duraklatılmış olarak belirli bir zamandan başlamak için `-replay-start 27 -replay-paused` kullanılabilir.

Kaynak depoda kayıt yeniden dışa aktarılabilir.

```bash
python -m scripts.export_unity_replay \
  --pilot-dir /yol/phase-11.4/pilot \
  --seed 43004 --scheduler SPT \
  --output unity-client/Assets/Resources/CombinedReplay.json
```

Linux oynatıcıyı yeniden derlemek için Unity Editor’ü batch modunda çalıştır.

```bash
/path/to/Unity -batchmode -nographics -quit \
  -projectPath /path/to/unity-client \
  -executeMethod ReplayBuild.BuildLinux \
  -replay-build-path /path/to/Linux/FactoryReplay.x86_64
```
