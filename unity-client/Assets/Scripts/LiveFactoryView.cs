using System.Collections.Generic;
using UnityEngine;

namespace FactorySchedulingAI.Live
{
    // Procedural, original industrial workcells. All state changes come from Python.
    public sealed class LiveFactoryView : MonoBehaviour
    {
        private sealed class Station
        {
            public Vector3 position;
            public string mode = "IDLE";
            public string beforeDown = "IDLE";
            public string job;
            public Renderer lamp;
            public Renderer monitor;
            public Transform spindle;
        }

        private sealed class Pallet
        {
            public Transform transform;
            public Renderer renderer;
            public Vector3 home;
            public Vector3 target;
        }

        private readonly Dictionary<string, Station> stations = new Dictionary<string, Station>();
        private readonly Dictionary<string, Pallet> pallets = new Dictionary<string, Pallet>();
        private readonly Dictionary<Color, Material> materials = new Dictionary<Color, Material>();
        private Material surfaceTemplate;
        private GameObject factoryRoot;
        private Camera sceneCamera;
        private float floorWidth;
        private float floorMinZ;
        private float floorMaxZ;
        private int lastWidth;
        private int lastHeight;
        private readonly Color shell = new Color(0.64f, 0.70f, 0.73f);
        private readonly Color steel = new Color(0.28f, 0.37f, 0.43f);
        private readonly Color dark = new Color(0.055f, 0.095f, 0.13f);
        private readonly Color idle = new Color(0.38f, 0.52f, 0.60f);
        private readonly Color busy = new Color(0.14f, 0.86f, 0.72f);
        private readonly Color setup = new Color(1f, 0.69f, 0.19f);
        private readonly Color down = new Color(1f, 0.29f, 0.29f);
        private readonly Color safety = new Color(0.86f, 0.60f, 0.16f);

        public int BusyCount => Count("BUSY");
        public int SetupCount => Count("SETUP");
        public int DownCount => Count("DOWN");
        public int StationCount => stations.Count;
        public int PalletCount => pallets.Count;
        public bool AnimateProcessing { get; set; }

        private int Count(string mode)
        {
            int count = 0;
            foreach (var station in stations.Values)
                if (station.mode == mode) count++;
            return count;
        }

        public Color ModeColor(string mode)
        {
            return mode == "BUSY" ? busy : mode == "SETUP" ? setup : mode == "DOWN" ? down : idle;
        }

        private Material MaterialFor(Color color)
        {
            if (materials.TryGetValue(color, out Material existing)) return existing;
            if (surfaceTemplate == null)
            {
                surfaceTemplate = Resources.Load<Material>("LiveFactorySurface");

                if (surfaceTemplate == null ||
                    surfaceTemplate.shader == null ||
                    surfaceTemplate.shader.name != "Standard" ||
                    !surfaceTemplate.shader.isSupported)
                {
                    throw new System.InvalidOperationException(
                        "LiveFactorySurface requires a supported Standard shader.");
                }

                Debug.Log(
                    "Live factory surface shader: " +
                    surfaceTemplate.shader.name
                );
            }

            var material = new Material(surfaceTemplate);
            if (material.HasProperty("_BaseColor")) material.SetColor("_BaseColor", color);
            if (material.HasProperty("_Color")) material.SetColor("_Color", color);
            if (material.HasProperty("_Smoothness")) material.SetFloat("_Smoothness", 0.30f);
            if (material.HasProperty("_Glossiness")) material.SetFloat("_Glossiness", 0.30f);
            materials[color] = material;
            return material;
        }

        private GameObject Shape(string name, PrimitiveType primitive, Vector3 position,
            Vector3 scale, Color color, Transform parent)
        {
            var shape = GameObject.CreatePrimitive(primitive);
            shape.name = name;
            shape.transform.SetParent(parent, false);
            shape.transform.localPosition = position;
            shape.transform.localScale = scale;
            shape.GetComponent<Renderer>().sharedMaterial = MaterialFor(color);
            var collider = shape.GetComponent<Collider>();
            if (collider != null) Destroy(collider);
            return shape;
        }

        private GameObject Box(string name, Vector3 position, Vector3 scale, Color color, Transform parent)
        {
            return Shape(name, PrimitiveType.Cube, position, scale, color, parent);
        }

        private void EnsureCamera()
        {
            if (sceneCamera != null) return;
            var cameraObject = new GameObject("Live Factory Camera");
            cameraObject.transform.SetParent(transform, false);
            sceneCamera = cameraObject.AddComponent<Camera>();
            sceneCamera.orthographic = true;
            sceneCamera.clearFlags = CameraClearFlags.SolidColor;
            sceneCamera.backgroundColor = new Color(0.045f, 0.075f, 0.11f);
            sceneCamera.nearClipPlane = 0.1f;
            sceneCamera.farClipPlane = 500f;
            // Match the factory region of the virtual 1440 x 900 dashboard.
            sceneCamera.rect = new Rect(0.012f, 0.419f, 0.666f, 0.498f);
            var lightObject = new GameObject("Factory Key Light");
            lightObject.transform.SetParent(transform, false);
            lightObject.transform.rotation = Quaternion.Euler(48, -32, 0);
            var light = lightObject.AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.25f;
            light.shadows = LightShadows.Soft;
            var fillObject = new GameObject("Factory Fill Light");
            fillObject.transform.SetParent(transform, false);
            fillObject.transform.rotation = Quaternion.Euler(62, 142, 0);
            var fill = fillObject.AddComponent<Light>();
            fill.type = LightType.Directional;
            fill.intensity = 0.32f;
            RenderSettings.ambientLight = new Color(0.56f, 0.59f, 0.64f);
        }

        public void Build(int jobCount, int machineCount)
        {
            EnsureCamera();
            AnimateProcessing = false;
            if (factoryRoot != null)
            {
                factoryRoot.SetActive(false);
                Destroy(factoryRoot);
            }
            stations.Clear();
            pallets.Clear();
            factoryRoot = new GameObject("Live Factory");
            factoryRoot.transform.SetParent(transform, false);
            Transform parent = factoryRoot.transform;

            int columns = Mathf.Clamp(machineCount, 1, 5);
            int rows = Mathf.CeilToInt(machineCount / (float)columns);
            floorWidth = Mathf.Max(columns * 4.65f + 2.2f, 12f);
            int trayColumns = Mathf.Max(1, Mathf.FloorToInt((floorWidth - 2.2f) / 1.28f));
            int trayRows = Mathf.CeilToInt(jobCount / (float)trayColumns);
            float trayDepth = Mathf.Max(2.5f, trayRows * 1.35f + 0.9f);
            floorMinZ = -trayDepth - 1.35f;
            floorMaxZ = (rows - 1) * 4.9f + 4.05f;
            float centerZ = (floorMinZ + floorMaxZ) / 2f;
            float depth = floorMaxZ - floorMinZ;

            Box("Plinth", new Vector3(0, -0.27f, centerZ),
                new Vector3(floorWidth + 0.5f, 0.48f, depth + 0.5f), dark, parent);
            Box("Factory concrete floor", new Vector3(0, -0.03f, centerZ),
                new Vector3(floorWidth, 0.12f, depth), new Color(0.36f, 0.42f, 0.46f), parent);
            // Floor expansion joints and safety lines, separated from the working cells.
            for (float x = -floorWidth / 2f + 2f; x < floorWidth / 2f; x += 2f)
                Box("Floor joint", new Vector3(x, 0.034f, centerZ),
                    new Vector3(0.025f, 0.006f, depth - 0.2f), steel, parent);
            for (float z = floorMinZ + 2f; z < floorMaxZ; z += 2f)
                Box("Floor joint", new Vector3(0, 0.035f, z),
                    new Vector3(floorWidth - 0.2f, 0.006f, 0.025f), steel, parent);
            foreach (float x in new[] { -floorWidth / 2f + 0.3f, floorWidth / 2f - 0.3f })
                Box("Safety edge", new Vector3(x, 0.05f, centerZ),
                    new Vector3(0.10f, 0.018f, depth - 0.5f), safety, parent);
            Box("Workcell lane", new Vector3(0, 0.05f, -0.5f),
                new Vector3(floorWidth - 0.6f, 0.025f, 0.12f), safety, parent);

            float bufferCenter = -trayDepth / 2f - 0.95f;
            Box("Buffer steel deck", new Vector3(0, 0.13f, bufferCenter),
                new Vector3(floorWidth - 1.35f, 0.21f, trayDepth), dark, parent);
            for (float x = -(floorWidth - 1.5f) / 2f + 0.15f; x < (floorWidth - 1.5f) / 2f; x += 0.45f)
                Box("Buffer roller", new Vector3(x, 0.25f, bufferCenter),
                    new Vector3(0.26f, 0.12f, trayDepth - 0.24f), steel, parent);
            foreach (float z in new[] { bufferCenter - trayDepth / 2f, bufferCenter + trayDepth / 2f })
                Box("Buffer guard", new Vector3(0, 0.34f, z),
                    new Vector3(floorWidth - 1.2f, 0.19f, 0.12f), shell, parent);

            // Repeated CNC-style workcells, modeled from original primitive meshes.
            for (int index = 0; index < machineCount; index++)
            {
                string id = "M" + (index + 1);
                var at = new Vector3((index % columns - (columns - 1) / 2f) * 4.65f,
                    0, index / columns * 4.9f + 1.45f);
                var unit = new GameObject("Station " + id);
                unit.transform.SetParent(parent, false);
                unit.transform.localPosition = at;
                Transform u = unit.transform;
                Box("Cell base", new Vector3(0, 0.15f, 0.13f),
                    new Vector3(3.78f, 0.28f, 3.55f), dark, u);
                Box("CNC lower cabinet", new Vector3(0, 0.59f, 0.62f),
                    new Vector3(3.2f, 0.66f, 1.96f), steel, u);
                Box("CNC rear enclosure", new Vector3(0, 1.55f, 1.05f),
                    new Vector3(3.2f, 1.82f, 1.12f), shell, u);
                Box("Upper crossbeam", new Vector3(0, 2.40f, 0.21f),
                    new Vector3(3.20f, 0.24f, 1.0f), shell, u);
                foreach (float x in new[] { -1.39f, 1.39f })
                    Box("Enclosure side column", new Vector3(x, 1.57f, 0.22f),
                        new Vector3(0.43f, 1.65f, 1.0f), shell, u);
                Box("Work chamber", new Vector3(0, 1.48f, 0.48f),
                    new Vector3(2.35f, 1.1f, 0.11f), dark, u);
                Box("Linear rail", new Vector3(0, 1.96f, 0.26f),
                    new Vector3(2.16f, 0.14f, 0.22f), steel, u);
                Box("Spindle carriage", new Vector3(0, 1.77f, 0.09f),
                    new Vector3(0.61f, 0.48f, 0.5f), steel, u);
                var spindle = Shape("Tool spindle", PrimitiveType.Cylinder,
                    new Vector3(0, 1.40f, 0.09f), new Vector3(0.27f, 0.25f, 0.27f), shell, u);
                Box("Spindle key", new Vector3(0.13f, 1.4f, 0.09f),
                    new Vector3(0.12f, 0.2f, 0.12f), safety, u).transform.SetParent(spindle.transform, true);
                Box("Work table", new Vector3(0, 0.75f, -0.40f),
                    new Vector3(2.57f, 0.24f, 1.43f), steel, u);
                for (int rail = 0; rail < 5; rail++)
                    Box("Table T-slot", new Vector3(-0.95f + rail * 0.48f, 0.88f, -0.40f),
                        new Vector3(0.055f, 0.025f, 1.24f), dark, u);
                Box("Console bracket", new Vector3(1.62f, 1.12f, -0.23f),
                    new Vector3(0.18f, 0.72f, 0.18f), dark, u);
                Box("Operator console", new Vector3(1.68f, 1.58f, -0.34f),
                    new Vector3(0.60f, 0.62f, 0.31f), steel, u);
                var monitor = Box("Console status display", new Vector3(1.68f, 1.69f, -0.51f),
                    new Vector3(0.45f, 0.24f, 0.035f), idle, u).GetComponent<Renderer>();
                for (int key = 0; key < 3; key++)
                    Box("Control button", new Vector3(1.52f + key * 0.16f, 1.45f, -0.51f),
                        new Vector3(0.09f, 0.08f, 0.035f), key == 2 ? down : shell, u);
                for (int vent = 0; vent < 5; vent++)
                    Box("Cooling vent", new Vector3(-1.02f, 0.44f + vent * 0.07f, -0.37f),
                        new Vector3(0.58f, 0.035f, 0.045f), dark, u);
                Shape("Beacon bracket", PrimitiveType.Cylinder, new Vector3(1.10f, 2.63f, 0.95f),
                    new Vector3(0.12f, 0.15f, 0.12f), dark, u);
                var lamp = Shape("Status beacon", PrimitiveType.Cylinder, new Vector3(1.10f, 2.87f, 0.95f),
                    new Vector3(0.30f, 0.12f, 0.30f), idle, u).GetComponent<Renderer>();
                for (int stripe = 0; stripe < 7; stripe++)
                    Box("Safety stripe", new Vector3(-1.52f + stripe * 0.50f, 0.035f, -1.82f),
                        new Vector3(0.25f, 0.018f, 0.16f), safety, u);
                stations[id] = new Station {
                    position = at, lamp = lamp, monitor = monitor, spindle = spindle.transform,
                };
            }

            for (int index = 0; index < jobCount; index++)
            {
                string id = "J" + (index + 1);
                int row = index / trayColumns;
                int itemsInRow = Mathf.Min(trayColumns, jobCount - row * trayColumns);
                Vector3 home = new Vector3((index % trayColumns - (itemsInRow - 1) / 2f) * 1.28f,
                    0.36f, -1.63f - row * 1.35f);
                var pallet = new GameObject(id);
                pallet.transform.SetParent(parent, false);
                pallet.transform.localPosition = home;
                Box("Pallet base", new Vector3(0, 0.05f, 0), new Vector3(0.98f, 0.12f, 0.92f),
                    new Color(0.23f, 0.28f, 0.31f), pallet.transform);
                foreach (float x in new[] { -0.32f, 0.32f })
                    Box("Pallet foot", new Vector3(x, -0.04f, 0),
                        new Vector3(0.14f, 0.1f, 0.78f), dark, pallet.transform);
                var cargo = Box("Workpiece", new Vector3(0, 0.29f, 0), new Vector3(0.76f, 0.36f, 0.68f),
                    idle, pallet.transform);
                Box("Machined face", new Vector3(0, 0.49f, 0),
                    new Vector3(0.51f, 0.045f, 0.46f), shell, pallet.transform);
                pallets[id] = new Pallet { transform = pallet.transform,
                    renderer = cargo.GetComponent<Renderer>(), home = home, target = home };
            }
            FitCamera();
        }

        private void FitCamera()
        {
            if (sceneCamera == null || factoryRoot == null) return;
            lastWidth = Screen.width;
            lastHeight = Screen.height;
            Vector3 center = factoryRoot.transform.TransformPoint(new Vector3(0, 0.6f,
                (floorMinZ + floorMaxZ) / 2f));
            sceneCamera.transform.position = center + new Vector3(3f, 23f, -27f);
            sceneCamera.transform.LookAt(center);
            float aspect = Mathf.Max(0.2f, Screen.width * sceneCamera.rect.width /
                Mathf.Max(1f, Screen.height * sceneCamera.rect.height));
            float horizontal = 0f, vertical = 0f;
            foreach (float x in new[] { -floorWidth / 2f - 0.3f, floorWidth / 2f + 0.3f })
            foreach (float y in new[] { -0.5f, 3.4f })
            foreach (float z in new[] { floorMinZ - 0.3f, floorMaxZ + 0.3f })
            {
                Vector3 offset = factoryRoot.transform.TransformPoint(new Vector3(x, y, z)) - center;
                horizontal = Mathf.Max(horizontal, Mathf.Abs(Vector3.Dot(offset, sceneCamera.transform.right)));
                vertical = Mathf.Max(vertical, Mathf.Abs(Vector3.Dot(offset, sceneCamera.transform.up)));
            }
            sceneCamera.orthographicSize = Mathf.Max(vertical, horizontal / aspect) * 1.08f;
        }

        private bool Project(Vector3 world, out Vector2 guiPosition)
        {
            guiPosition = Vector2.zero;
            if (sceneCamera == null) return false;
            Vector3 pixel = sceneCamera.WorldToScreenPoint(world);
            if (pixel.z <= 0) return false;
            guiPosition = new Vector2(pixel.x * 1440f / Mathf.Max(1, Screen.width),
                (Screen.height - pixel.y) * 900f / Mathf.Max(1, Screen.height));
            return guiPosition.x > 20f && guiPosition.x < 975f &&
                guiPosition.y > 96f && guiPosition.y < 525f;
        }

        public bool TryMachineLabel(int index, out Vector2 position, out string mode, out string job)
        {
            position = Vector2.zero;
            mode = "";
            job = "";
            if (factoryRoot == null || !stations.TryGetValue("M" + index, out Station station))
                return false;
            mode = station.mode;
            job = station.job ?? "";
            return Project(factoryRoot.transform.TransformPoint(station.position + new Vector3(0, 3.10f, 0.20f)),
                out position);
        }

        public bool TryPalletLabel(int index, out Vector2 position)
        {
            position = Vector2.zero;
            if (!pallets.TryGetValue("J" + index, out Pallet pallet)) return false;
            return Project(pallet.transform.TransformPoint(new Vector3(0, 0.60f, 0)), out position);
        }

        private void SetMode(Station station, string mode)
        {
            station.mode = mode;
            var material = MaterialFor(ModeColor(mode));
            station.lamp.sharedMaterial = material;
            station.monitor.sharedMaterial = material;
        }

        public void ApplyMachineEvent(BridgePayload value)
        {
            if (string.IsNullOrEmpty(value.machine_id) ||
                !stations.TryGetValue(value.machine_id, out Station station)) return;
            switch (value.@event)
            {
                case "operation_started":
                case "setup_started":
                    station.job = value.job_id;
                    string mode = value.@event == "operation_started" ? "BUSY" : "SETUP";
                    if (station.mode != "DOWN") SetMode(station, mode);
                    else station.beforeDown = mode;
                    Move(value.job_id, station.position + new Vector3(0, 0.94f, -0.43f),
                        station.mode == "DOWN" ? down : ModeColor(mode));
                    break;
                case "operation_completed":
                    if (!string.IsNullOrEmpty(value.job_id) &&
                        pallets.TryGetValue(value.job_id, out Pallet completed))
                        Move(value.job_id, completed.home, idle);
                    station.job = null;
                    if (station.mode != "DOWN") SetMode(station, "IDLE");
                    else station.beforeDown = "IDLE";
                    break;
                case "setup_completed":
                    if (station.mode != "DOWN") SetMode(station, "IDLE");
                    else station.beforeDown = "IDLE";
                    break;
                case "machine_breakdown":
                case "repair_started":
                    if (station.mode != "DOWN") station.beforeDown = station.mode;
                    SetMode(station, "DOWN");
                    Tint(station.job, down);
                    break;
                case "repair_completed":
                    if (station.mode == "DOWN")
                    {
                        SetMode(station, station.beforeDown);
                        Tint(station.job, ModeColor(station.beforeDown));
                    }
                    break;
            }
        }

        private void Tint(string id, Color color)
        {
            if (!string.IsNullOrEmpty(id) && pallets.TryGetValue(id, out Pallet pallet))
                pallet.renderer.sharedMaterial = MaterialFor(color);
        }

        private void Move(string id, Vector3 position, Color color)
        {
            if (string.IsNullOrEmpty(id) || !pallets.TryGetValue(id, out Pallet pallet)) return;
            pallet.target = position;
            Tint(id, color);
        }

        public void Complete()
        {
            AnimateProcessing = false;
            foreach (var station in stations.Values)
            {
                station.job = null;
                if (station.mode != "DOWN") SetMode(station, "IDLE");
            }
            foreach (var pallet in pallets.Values)
            {
                pallet.target = pallet.home;
                pallet.renderer.sharedMaterial = MaterialFor(busy);
            }
        }

        private void Update()
        {
            if (Screen.width != lastWidth || Screen.height != lastHeight) FitCamera();
            float blend = 1f - Mathf.Exp(-10f * Time.unscaledDeltaTime);
            foreach (var pallet in pallets.Values)
                pallet.transform.localPosition =
                    Vector3.Lerp(pallet.transform.localPosition, pallet.target, blend);
            if (AnimateProcessing)
                foreach (var station in stations.Values)
                    if (station.mode == "BUSY" && station.spindle != null)
                        station.spindle.Rotate(0, 180f * Time.unscaledDeltaTime, 0, Space.Self);
        }

        private void OnDestroy()
        {
            foreach (var material in materials.Values)
                if (material != null) Destroy(material);
        }
    }
}
