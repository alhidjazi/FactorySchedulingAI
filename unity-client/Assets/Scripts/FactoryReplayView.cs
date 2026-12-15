using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;

namespace FactoryReplay
{
    public sealed class FactoryReplayView : MonoBehaviour
    {
        private const float LayoutWidth = 1440, LayoutHeight = 900;
        private static readonly Rect Stage = new(30, 117, 970, 462);
        private static readonly Color Background = Hex(0x0B131C), Panel = Hex(0x14212D),
            Ink = Hex(0xE7F0F5), Muted = Hex(0xA7B9C7), Rail = Hex(0x263B4A),
            Cyan = Hex(0x4DDAC9), Gold = Hex(0xF2BA62), Coral = Hex(0xFF8075),
            Green = Hex(0x75DEA0), Idle = Hex(0x7890A4);
        private static readonly Color[] FamilyColors = { Hex(0x76B5F7), Hex(0xC3A5FF), Hex(0x81D6ED) };
        private static readonly float[] Speeds = { 0.5f, 1, 2, 4, 8 };
        private static readonly CultureInfo Turkish = CultureInfo.GetCultureInfo("tr-TR");

        private readonly List<Renderer> lights = new();
        private readonly Dictionary<string, Transform> tokens = new();
        private readonly Dictionary<int, GUIStyle> styles = new();
        private Camera viewCamera;
        private ReplayTimeline timeline;
        private Material surface;
        private string failure;
        private bool playing = true, snap = true;
        private int speedIndex = 2;
        private float scale;
        private Vector2 offset;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Bootstrap()
        {
            if (UnityEngine.SceneManagement.SceneManager.GetActiveScene().name
                != "FactoryReplay")
            {
                return;
            }

            new GameObject("Factory replay").AddComponent<FactoryReplayView>();
        }

        private void Awake()
        {
            Application.targetFrameRate = 60;
            try
            {
                string path = Option("-replay-file");
                string json = path == null ? Resources.Load<TextAsset>("CombinedReplay").text : File.ReadAllText(path);
                timeline = new ReplayTimeline(JsonUtility.FromJson<ReplayRecording>(json));
                BuildFactory();
                string start = Option("-replay-start");
                if (start != null)
                    timeline.Seek(double.Parse(start, NumberStyles.Float, CultureInfo.InvariantCulture));
                playing = !HasOption("-replay-paused");
                UpdateWorld();
                string snapshot = Option("-replay-snapshot");
                if (snapshot != null) StartCoroutine(Capture(snapshot));
            }
            catch (Exception error)
            {
                failure = error.Message;
                Debug.LogException(error);
            }
        }

        private IEnumerator Capture(string path)
        {
            yield return new WaitForEndOfFrame();
            ScreenCapture.CaptureScreenshot(path);
            string modes = string.Join(", ", timeline.Machines.Select(pair => pair.Key + "=" + pair.Value.Mode));
            Debug.Log($"Replay frame t={timeline.Time:F3}: {modes}; applied {timeline.EventIndex}/{timeline.Recording.events.Length} events.");
            if (HasOption("-replay-exit"))
            {
                yield return new WaitForSecondsRealtime(0.75f);
                Application.Quit();
            }
        }

        private static bool HasOption(string name) => Environment.GetCommandLineArgs().Contains(name);

        private static string Option(string name)
        {
            string[] args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, name);
            return index >= 0 && index + 1 < args.Length ? args[index + 1] : null;
        }

        private void BuildFactory()
        {
            QualitySettings.antiAliasing = 4;
            surface = new Material(Resources.Load<Shader>("ReplaySurface"));
            viewCamera = new GameObject("Factory camera").AddComponent<Camera>();
            viewCamera.orthographic = true;
            viewCamera.orthographicSize = 5.05f;
            viewCamera.clearFlags = CameraClearFlags.SolidColor;
            viewCamera.backgroundColor = Hex(0x101D28);
            viewCamera.transform.position = new Vector3(4.8f, 13.6f, -17f);
            viewCamera.transform.LookAt(new Vector3(0, 0.12f, 0.4f));

            Box("Floor slab", new Vector3(0, -0.24f, 0.5f), new Vector3(15.2f, .42f, 9.6f), Hex(0x35495B));
            Box("Floor", new Vector3(0, -0.037f, 0.50f), new Vector3(15.2f, .04f, 9.6f), Hex(0x243746));
            for (int i = -7; i <= 7; ++i)
                Box("Floor joint", new Vector3(i, -0.010f, 0.5f), new Vector3(.018f, .005f, 9.56f), Hex(0x304554));
            for (int i = -4; i <= 5; ++i)
                Box("Floor joint", new Vector3(0, -0.009f, i), new Vector3(15.16f, .005f, .018f), Hex(0x304554));

            BuildRack("Ready queue", -2.72f);
            BuildRack("Finished jobs", 4f);
            for (int i = 0; i < timeline.Recording.machines.Length; i++)
            {
                float x = MachineX(i);
                string id = timeline.Recording.machines[i];
                Box(id + " bay", new Vector3(x, .05f, .86f), new Vector3(3.26f, .18f, 3.85f), Hex(0x3B5264));
                Box(id + " workbench", new Vector3(x, .18f, -.48f), new Vector3(2.66f, .2f, .85f), Hex(0x263844));
                Box(id + " cabinet", new Vector3(x, .77f, 1.08f), new Vector3(2.6f, 1.32f, 1.95f), Hex(0x728997));
                Box(id + " fascia", new Vector3(x, .82f, .08f), new Vector3(2.33f, 1.03f, .075f), Hex(0x1D3442));
                Box(id + " window", new Vector3(x - .35f, .92f, .024f), new Vector3(1.27f, .56f, .04f), Hex(0x436E7F));
                for (int grille = 0; grille < 5; grille++)
                    Box(id + " vent", new Vector3(x + .70f, .63f + grille * .11f, .024f), new Vector3(.39f, .035f, .048f), Hex(0x98B1BC));
                Box(id + " top", new Vector3(x, 1.48f, 1.08f), new Vector3(2.52f, .14f, 1.86f), Hex(0x8EA3AE));
                lights.Add(Box(id + " status light", new Vector3(x, 1.60f, .28f),
                    new Vector3(2.28f, .12f, .32f), Idle));
            }

            foreach (RecordedJob job in timeline.Recording.jobs)
            {
                Color color = FamilyColor(job.family);
                var token = Box(job.job_id, Vector3.zero, new Vector3(.70f, .26f, .59f), color).transform;
                var top = Box(job.job_id + " material", Vector3.zero, new Vector3(.49f, .13f, .39f), Color.Lerp(color, Color.white, .28f)).transform;
                top.SetParent(token, true);
                top.localPosition = new Vector3(0, .57f, 0);
                tokens.Add(job.job_id, token);
            }
        }

        private void BuildRack(string name, float z)
        {
            Box(name, new Vector3(0, .10f, z), new Vector3(12.5f, .19f, .94f), Hex(0x192B37));
            for (int i = 0; i < 10; i++)
            {
                float x = JobX(i);
                Box(name + " slot", new Vector3(x, .207f, z), new Vector3(.91f, .025f, .68f), Hex(0x456072));
            }
        }

        private Renderer Box(string name, Vector3 position, Vector3 size, Color color)
        {
            GameObject item = GameObject.CreatePrimitive(PrimitiveType.Cube);
            item.name = name;
            item.transform.SetPositionAndRotation(position, Quaternion.identity);
            item.transform.localScale = size;
            Destroy(item.GetComponent<Collider>());
            Renderer renderer = item.GetComponent<Renderer>();
            renderer.sharedMaterial = surface;
            Tint(renderer, color);
            return renderer;
        }

        private static void Tint(Renderer renderer, Color color)
        {
            var block = new MaterialPropertyBlock();
            block.SetColor("_Color", color);
            renderer.SetPropertyBlock(block);
        }

        private static float MachineX(int index) => (index - 1) * 4.22f;
        private static float JobX(int index) => (index - 4.5f) * 1.19f;

        private void Update()
        {
            if (timeline == null || failure != null) return;
            if (playing)
            {
                timeline.Advance(Time.unscaledDeltaTime * Speeds[speedIndex]);
                if (timeline.Time >= timeline.Recording.duration)
                {
                    playing = false;
                    int completed = timeline.Recording.jobs.Count(job =>
                        timeline.Jobs[job.job_id].Completed == job.operation_count);
                    Debug.Log($"Replay finished: {completed}/{timeline.Recording.jobs.Length} jobs; {timeline.EventIndex} events.");
                }
            }
            UpdateWorld();
        }

        private void UpdateWorld()
        {
            scale = Mathf.Min(Screen.width / LayoutWidth, Screen.height / LayoutHeight);
            offset = new Vector2((Screen.width - LayoutWidth * scale) / 2, (Screen.height - LayoutHeight * scale) / 2);
            viewCamera.rect = new Rect(
                (offset.x + Stage.x * scale) / Screen.width,
                1 - (offset.y + Stage.yMax * scale) / Screen.height,
                Stage.width * scale / Screen.width, Stage.height * scale / Screen.height);

            for (int i = 0; i < lights.Count; ++i)
                Tint(lights[i], ModeColor(timeline.Machines[timeline.Recording.machines[i]].Mode));

            for (int i = 0; i < timeline.Recording.jobs.Length; ++i)
            {
                RecordedJob job = timeline.Recording.jobs[i];
                JobFrame frame = timeline.Jobs[job.job_id];
                Transform token = tokens[job.job_id];
                bool released = timeline.Time >= job.release_time;
                if (token.gameObject.activeSelf != released) token.gameObject.SetActive(released);
                Vector3 destination;
                if (frame.Completed == job.operation_count)
                    destination = new Vector3(JobX(i), .37f, 4);
                else if (frame.Machine.Length > 0)
                    destination = new Vector3(MachineX(Array.IndexOf(timeline.Recording.machines, frame.Machine)), .38f, -.49f);
                else
                    destination = new Vector3(JobX(i), .37f, -2.72f);
                if (snap) token.position = destination;
                else token.position = Vector3.Lerp(token.position, destination, Mathf.Clamp01(Time.unscaledDeltaTime * 10));
            }
            snap = false;
        }

        private void OnGUI()
        {
            if (failure != null)
            {
                GUI.Label(new Rect(20, 20, Screen.width - 40, 100), "Kayıt açılamadı: " + failure);
                return;
            }
            if (timeline == null) return;
            Matrix4x4 previous = GUI.matrix;
            GUI.matrix = Matrix4x4.TRS(offset, Quaternion.identity, new Vector3(scale, scale, 1));
            DrawHeader();
            DrawStage();
            DrawJobs();
            DrawTimeline();
            HandleShortcuts();
            GUI.matrix = previous;
        }

        private void DrawHeader()
        {
            Fill(new Rect(0, 0, 1440, 115), Background);
            Text(new Rect(30, 22, 780, 43), "Üretim hattı", 37, Ink, true);
            var log = timeline.Recording;
            Text(new Rect(32, 74, 755, 29), $"Birleşik stres   /   10 iş · 3 makine   /   {log.scheduler}   /   Seed {log.seed}", 18, Muted);
            Text(new Rect(1114, 26, 294, 43),
                $"{Number(timeline.Time)} / {Number(log.duration)}", 32, Ink, true, TextAnchor.MiddleRight);
            Text(new Rect(1114, 75, 294, 25), "Simülasyon zamanı", 16, Muted, false, TextAnchor.MiddleRight);
            Fill(new Rect(30, 111, 1380, 2), Rail);
        }

        private void DrawStage()
        {
            Fill(new Rect(0, 115, 30, 464), Background);
            Fill(new Rect(1000, 115, 440, 464), Background);
            Text(new Rect(48, 127, 328, 25), "FABRİKA GÖRÜNÜMÜ", 15, Muted, true);
            WorldTag(new Vector3(-6.55f, .2f, -2.65f), "Hazır", Muted);
            WorldTag(new Vector3(-7.75f, .2f, 4.65f), "Çıkış", Muted);
            for (int index = 0; index < lights.Count; index++)
            {
                string id = timeline.Recording.machines[index];
                MachineFrame machine = timeline.Machines[id];
                Vector2 position = Project(new Vector3(MachineX(index), 1.91f, 1.1f));
                var card = new Rect(position.x - 78, position.y - 41, 156, 42);
                Fill(card, Background);
                Fill(new Rect(card.x, card.y, 4, card.height), ModeColor(machine.Mode));
                Text(new Rect(card.x + 10, card.y, 142, 22), id + "  " + ModeName(machine.Mode), 15, Ink, true);
                string detail = machine.Mode != MachineMode.Idle ? OperationLabel(machine.Operation) : "Atama bekliyor";
                if (machine.Mode == MachineMode.Down && machine.SuspendedMode == MachineMode.Setup)
                    detail += " · hazırlık kesildi";
                Text(new Rect(card.x + 10, card.y + 21, 142, 18), detail, 12, ModeColor(machine.Mode));
            }

            foreach (var entry in tokens)
            {
                if (!entry.Value.gameObject.activeSelf) continue;
                Vector2 point = Project(entry.Value.position + Vector3.up * .4f);
                Text(new Rect(point.x - 20, point.y - 11, 40, 19), entry.Key, 12, Ink, true, TextAnchor.MiddleCenter);
            }

            DrawLegend(new Rect(49, 548, 720, 22));
        }

        private void DrawLegend(Rect rect)
        {
            string[] labels = { "İşlem", "Hazırlık", "Arıza / onarım", "Boş" };
            Color[] colors = { Cyan, Gold, Coral, Idle };
            for (int i = 0; i < labels.Length; i++)
            {
                float x = rect.x + 145 * i;
                Fill(new Rect(x, rect.y + 7, 10, 10), colors[i]);
                Text(new Rect(x + 17, rect.y, 128, 24), labels[i], 14, Ink);
            }
        }

        private void DrawJobs()
        {
            Fill(new Rect(1018, 117, 392, 462), Panel);
            int complete = timeline.Recording.jobs.Count(job => timeline.Jobs[job.job_id].Completed == job.operation_count);
            Text(new Rect(1036, 129, 210, 32), "İş akışı", 23, Ink, true);
            Text(new Rect(1227, 134, 165, 24), $"{complete}/10 tamamlandı", 15, Green, false, TextAnchor.MiddleRight);
            float y = 172;
            foreach (RecordedJob job in timeline.Recording.jobs)
            {
                JobFrame state = timeline.Jobs[job.job_id];
                Color statusColor = Muted;
                string status = "Sıra bekliyor";
                if (timeline.Time < job.release_time) status = "Henüz gelmedi";
                else if (state.Completed == job.operation_count) { status = "Tamamlandı"; statusColor = Green; }
                else if (state.Machine.Length > 0)
                {
                    MachineFrame machine = timeline.Machines[state.Machine];
                    status = state.Machine + " · " + ModeName(machine.Mode);
                    statusColor = ModeColor(machine.Mode);
                }
                else { status = "Hazır"; statusColor = Ink; }

                Fill(new Rect(1036, y + 6, 4, 12), FamilyColor(job.family));
                Text(new Rect(1047, y, 37, 24), job.job_id, 15, Ink, true);
                Text(new Rect(1089, y, 37, 24), job.family, 13, Muted);
                Text(new Rect(1132, y, 172, 24), status, 14, statusColor);
                Text(new Rect(1317, y, 75, 24), $"{state.Completed}/{job.operation_count}", 14, Muted, false, TextAnchor.MiddleRight);
                Fill(new Rect(1036, y + 23, 356, 1), Rail);
                y += 25;
            }

            Text(new Rect(1036, 435, 345, 25), "Son olaylar", 16, Ink, true);
            for (int i = 0; i < 4 && i < timeline.EventIndex; i++)
            {
                RecordedEvent item = timeline.Recording.events[timeline.EventIndex - 1 - i];
                string label = EventLabel(item);
                Color accent = item.@event.StartsWith("repair") || item.@event == "machine_breakdown" ? Coral : Muted;
                float rowY = 462 + i * 23;
                Text(new Rect(1036, rowY, 64, 21), Number(item.time), 13, accent);
                Text(new Rect(1100, rowY, 292, 21), label, 13, Ink);
            }
        }

        private void DrawTimeline()
        {
            Fill(new Rect(0, 579, 1440, 321), Background);
            Fill(new Rect(30, 598, 1380, 272), Panel);
            Text(new Rect(49, 610, 290, 40), "Makine zaman çizelgesi", 24, Ink, true);
            if (Button(new Rect(390, 616, 104, 31), playing ? "Duraklat" : "Oynat", true)) TogglePlayback();
            if (Button(new Rect(503, 616, 67, 31), "Önceki")) Step(-1);
            if (Button(new Rect(579, 616, 78, 31), "Sonraki")) Step(1);
            if (Button(new Rect(666, 616, 90, 31), "Başa dön")) Seek(0);

            Text(new Rect(1080, 616, 63, 31), "Hız", 14, Muted);
            for (int i = 0; i < Speeds.Length; i++)
            {
                string label = Speeds[i].ToString("0.#", Turkish) + "×";
                if (Button(new Rect(1132 + i * 50, 616, 43, 31), label, i == speedIndex)) speedIndex = i;
            }

            const float x = 127, width = 1258;
            const float top = 678, laneHeight = 38;
            double duration = timeline.Recording.duration;
            for (int index = 0; index < timeline.Recording.machines.Length; index++)
            {
                string id = timeline.Recording.machines[index];
                float y = top + index * laneHeight;
                Text(new Rect(52, y, 55, 28), id, 17, Ink, true);
                Fill(new Rect(x, y, width, 27), Rail);
                foreach (MachineSpan segment in timeline.Spans)
                {
                    if (segment.Machine != id) continue;
                    float start = x + width * (float)(segment.Start / duration);
                    float end = x + width * (float)(segment.End / duration);
                    Fill(new Rect(start, y, Mathf.Max(1, end - start - 1), 27), ModeColor(segment.Mode));
                    if (end - start > 28)
                        Text(new Rect(start, y, end - start, 27),
                            segment.Mode == MachineMode.Down ? "Arıza" : segment.Job,
                            12, Background, true, TextAnchor.MiddleCenter);
                }
            }

            var grid = new Rect(x, 671, width, 119);
            float cursor = x + width * (float)(timeline.Time / duration);
            Fill(new Rect(cursor - 1, grid.y, 2, grid.height), Color.white);
            for (int tick = 0; tick <= duration; tick += 10)
            {
                float where = x + width * (float)(tick / duration);
                Fill(new Rect(where, 793, 1, 6), Muted);
                Text(new Rect(where - 20, 800, 40, 21), tick.ToString(Turkish), 12, Muted, false, TextAnchor.MiddleCenter);
            }

            int slider = GUIUtility.GetControlID(FocusType.Passive);
            Event input = Event.current;
            if ((input.type == EventType.MouseDown && input.button == 0 && grid.Contains(input.mousePosition)) ||
                (input.type == EventType.MouseDrag && GUIUtility.hotControl == slider))
            {
                GUIUtility.hotControl = slider;
                Seek((input.mousePosition.x - x) / width * duration);
                input.Use();
            }
            else if (input.type == EventType.MouseUp && GUIUtility.hotControl == slider)
            {
                GUIUtility.hotControl = 0;
                input.Use();
            }

            Text(new Rect(49, 829, 760, 24),
                "Zaman çizelgesine tıkla veya sürükle · Boşluk: oynat / duraklat · Oklar: olaylara git", 13, Muted);
            Text(new Rect(978, 829, 407, 24),
                $"Kayıt özeti   {timeline.Recording.setup_count} hazırlık   ·   {timeline.Recording.events.Length} olay",
                13, Muted, false, TextAnchor.MiddleRight);
        }

        private void HandleShortcuts()
        {
            Event input = Event.current;
            if (input.type != EventType.KeyDown) return;
            switch (input.keyCode)
            {
                case KeyCode.Space: TogglePlayback(); break;
                case KeyCode.LeftArrow: Step(-1); break;
                case KeyCode.RightArrow: Step(1); break;
                case KeyCode.Home: Seek(0); break;
                default: return;
            }
            input.Use();
        }

        private void TogglePlayback()
        {
            if (timeline.Time >= timeline.Recording.duration) Seek(0);
            playing = !playing;
        }

        private void Step(int direction)
        {
            double[] markers = timeline.Markers;
            int index = Array.BinarySearch(markers, timeline.Time);
            int destination = index >= 0 ? index + direction : (~index) - (direction < 0 ? 1 : 0);
            Seek(markers[Mathf.Clamp(destination, 0, markers.Length - 1)]);
        }

        private void Seek(double time)
        {
            playing = false;
            timeline.Seek(time);
            snap = true;
            UpdateWorld();
        }

        private Vector2 Project(Vector3 world)
        {
            Vector3 pixel = viewCamera.WorldToScreenPoint(world);
            return new Vector2((pixel.x - offset.x) / scale, (Screen.height - pixel.y - offset.y) / scale);
        }

        private void WorldTag(Vector3 world, string title, Color color)
        {
            Vector2 center = Project(world);
            var rect = new Rect(center.x - 34, center.y - 12, 68, 24);
            Fill(rect, Background);
            Text(rect, title, 13, color, true, TextAnchor.MiddleCenter);
        }

        private bool Button(Rect rect, string label, bool selected = false)
        {
            bool hover = rect.Contains(Event.current.mousePosition);
            Fill(rect, selected ? Cyan : hover ? Idle : Rail);
            return GUI.Button(rect, label, Style(14, selected || hover ? Background : Ink, true, TextAnchor.MiddleCenter));
        }

        private static string Number(double number) => number.ToString("0.00", Turkish);

        private void Text(Rect rect, string value, int size, Color color, bool bold = false,
            TextAnchor anchor = TextAnchor.MiddleLeft) => GUI.Label(rect, value, Style(size, color, bold, anchor));

        private GUIStyle Style(int size, Color color, bool bold, TextAnchor anchor)
        {
            int key = HashCode.Combine(size, color, bold, anchor);
            if (styles.TryGetValue(key, out GUIStyle style)) return style;
            style = new GUIStyle
            {
                alignment = anchor, fontSize = size, fontStyle = bold ? FontStyle.Bold : FontStyle.Normal,
                clipping = TextClipping.Clip, richText = false,
            };
            style.normal.textColor = color;
            style.hover.textColor = color;
            style.active.textColor = color;
            styles[key] = style;
            return style;
        }

        private static void Fill(Rect rect, Color color)
        {
            Color previous = GUI.color;
            GUI.color = color;
            GUI.DrawTexture(rect, Texture2D.whiteTexture);
            GUI.color = previous;
        }

        private static Color FamilyColor(string family) => family switch
        {
            "F1" => FamilyColors[0], "F2" => FamilyColors[1], _ => FamilyColors[2],
        };

        private static Color ModeColor(MachineMode mode) => mode switch
        {
            MachineMode.Setup => Gold, MachineMode.Down => Coral,
            MachineMode.Processing => Cyan, _ => Idle,
        };

        private static string ModeName(MachineMode mode) => mode switch
        {
            MachineMode.Setup => "Hazırlık", MachineMode.Down => "Onarım",
            MachineMode.Processing => "İşlem", _ => "Boş",
        };

        private static string OperationLabel(string value) => value.Replace("_", " · ");

        private static string EventLabel(RecordedEvent item)
        {
            string name = item.@event switch
            {
                "setup_started" => "Hazırlık başladı",
                "setup_completed" => "Hazırlık bitti",
                "operation_started" => "İşlem başladı",
                "operation_completed" => "İşlem bitti",
                "machine_breakdown" => "Makine arızası",
                "repair_started" => "Onarım başladı",
                "repair_completed" => "Onarım bitti",
                _ => item.@event,
            };
            return item.machine_id + " · " + name + (item.operation_id.Length == 0 ? "" : " · " + OperationLabel(item.operation_id));
        }

        private static Color Hex(int value) => new Color32((byte)(value >> 16), (byte)(value >> 8), (byte)value, 255);
    }
}
