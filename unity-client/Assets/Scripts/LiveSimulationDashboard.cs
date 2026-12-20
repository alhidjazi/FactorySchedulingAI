using UnityEngine;

namespace FactorySchedulingAI.Live
{
    public sealed class LiveSimulationDashboard : MonoBehaviour
    {
        public LiveSimulationController controller;

        private Vector2 scroll;
        private Vector2 timelineScroll;
        private int analyticsTab;
        private int metricIndex;
        private GUIStyle centered;
        private GUIStyle segmentLabel;
        private GUIStyle rightAligned;

        private static readonly string[] MetricNames = {
            "Makespan", "Total tardiness", "Mean flow", "Mean tardiness", "Utilization",
        };
        private GUIStyle heading;
        private GUIStyle section;
        private GUIStyle body;
        private GUIStyle muted;
        private GUIStyle button;
        private GUIStyle field;
        private GUIStyle card;
        private GUIStyle metric;
        private Texture2D panel;
        private Texture2D control;
        private Texture2D selected;

        private static readonly Color Background = new Color(0.045f, 0.075f, 0.11f);
        private static readonly Color Surface = new Color(0.08f, 0.13f, 0.19f);
        private static readonly Color Ink = new Color(0.88f, 0.94f, 0.98f);
        private static readonly Color MutedInk = new Color(0.57f, 0.68f, 0.76f);
        private static readonly Color Accent = new Color(0.15f, 0.84f, 0.72f);
        private static readonly Color Amber = new Color(1f, 0.69f, 0.19f);

        private Texture2D Texture(Color color)
        {
            var result = new Texture2D(1, 1);
            result.SetPixel(0, 0, color);
            result.Apply();
            return result;
        }

        private void InitializeStyles()
        {
            if (heading != null) return;
            panel = Texture(Surface);
            control = Texture(new Color(0.13f, 0.21f, 0.28f));
            selected = Texture(new Color(0.12f, 0.49f, 0.46f));

            heading = new GUIStyle(GUI.skin.label) { fontSize = 26, fontStyle = FontStyle.Bold };
            heading.normal.textColor = Ink;
            section = new GUIStyle(GUI.skin.label) { fontSize = 17, fontStyle = FontStyle.Bold };
            section.normal.textColor = Accent;
            body = new GUIStyle(GUI.skin.label) { fontSize = 15, wordWrap = true };
            body.normal.textColor = Ink;
            muted = new GUIStyle(body) { fontSize = 13 };
            muted.normal.textColor = MutedInk;
            metric = new GUIStyle(heading) { fontSize = 22 };
            metric.normal.textColor = Ink;
            centered = new GUIStyle(muted) { alignment = TextAnchor.MiddleCenter, wordWrap = false };
            centered.normal.textColor = Ink;
            segmentLabel = new GUIStyle(centered) { fontSize = 11, fontStyle = FontStyle.Bold };
            segmentLabel.normal.textColor = new Color(0.05f, 0.10f, 0.13f);
            rightAligned = new GUIStyle(body) { alignment = TextAnchor.MiddleRight, wordWrap = false };

            button = new GUIStyle(GUI.skin.button) {
                fontSize = 14, fontStyle = FontStyle.Bold, fixedHeight = 31,
                margin = new RectOffset(2, 2, 3, 3)
            };
            button.normal.background = control;
            button.normal.textColor = Ink;
            button.hover.background = selected;
            button.hover.textColor = Color.white;
            button.active.background = selected;
            button.active.textColor = Color.white;
            button.onNormal.background = selected;
            button.onNormal.textColor = Color.white;
            field = new GUIStyle(GUI.skin.textField) {
                fontSize = 15, fixedHeight = 29, padding = new RectOffset(8, 8, 5, 4)
            };
            field.normal.background = control;
            field.normal.textColor = Ink;
            field.focused.background = control;
            field.focused.textColor = Ink;
            card = new GUIStyle(GUI.skin.box) {
                padding = new RectOffset(10, 10, 9, 9), margin = new RectOffset(0, 0, 4, 5)
            };
            card.normal.background = panel;
        }

        private static void Fill(Rect rect, Color color)
        {
            Color previous = GUI.color;
            GUI.color = color;
            GUI.DrawTexture(rect, Texture2D.whiteTexture);
            GUI.color = previous;
        }

        private void Readout(string title, string value)
        {
            GUILayout.BeginVertical(card);
            GUILayout.Label(title, muted);
            GUILayout.Label(value, metric);
            GUILayout.EndVertical();
        }

        private bool CanConfigure()
        {
            string status = controller.Status;
            return status == "idle" || status == "configured" || status == "completed" ||
                status == "stopped" || status == "error";
        }

        private void Command(string label, string command, bool allowed)
        {
            bool previous = GUI.enabled;
            GUI.enabled = previous && allowed && controller.Connected && !controller.Pending;
            if (GUILayout.Button(label, button)) controller.Send(command);
            GUI.enabled = previous;
        }

        private void DrawTop()
        {
            Fill(new Rect(0, 0, 1440, 68), Background);
            GUI.Label(new Rect(22, 9, 560, 36), "FACTORY SCHEDULING AI", heading);
            GUI.Label(new Rect(25, 44, 620, 20), "Dynamic production scheduling  /  Live digital twin", muted);

            var state = controller.State;
            string status = controller.Connecting ? "CONNECTING" :
                controller.Connected ? controller.Status.ToUpperInvariant() : "OFFLINE";
            var statusStyle = new GUIStyle(section);
            statusStyle.normal.textColor = controller.Connected ? Accent : Amber;
            GUI.Label(new Rect(758, 15, 220, 30), status, statusStyle);
            GUI.Label(new Rect(758, 43, 226, 20), state == null ? "No active session" :
                "Time " + state.current_time.ToString("0.00") + "  |  Step " + state.step_count, muted);
            GUI.Label(new Rect(1010, 15, 395, 31), "LIVE CONTROL CENTER", section);
            GUI.Label(new Rect(1010, 43, 395, 20), "Protocol 1.0  ·  Python / Unity", muted);
        }

        private void DrawFactoryOverlay()
        {
            var view = controller.factoryView;
            var state = controller.State;
            Fill(new Rect(10, 68, 978, 492), new Color(0.045f, 0.075f, 0.11f, 0.01f));
            GUI.Label(new Rect(22, 77, 360, 26), "FACTORY FLOOR", section);
            string scheduler = state?.configuration?.scheduler ?? "No configured run";
            string scenario = state?.configuration?.scenario?.Summary() ?? "Waiting for configuration";
            GUI.Label(new Rect(25, 105, 590, 23), scheduler + " / " + scenario, muted);
            for (int i = 1; i <= view.StationCount; i++)
            {
                if (!view.TryMachineLabel(i, out Vector2 pos, out string mode, out string job))
                    continue;
                float width = view.StationCount <= 6 ? 106f : 64f;
                float left = Mathf.Clamp(pos.x - width / 2f, 19f, 975f - width);
                float top = Mathf.Clamp(pos.y - 18f, 132f, 489f);
                Rect tag = new Rect(left, top, width, view.StationCount <= 6 ? 34f : 23f);
                Fill(tag, new Color(0.06f, 0.10f, 0.15f, 0.96f));
                Fill(new Rect(tag.x, tag.y, 3, tag.height), view.ModeColor(mode));
                GUI.Label(new Rect(tag.x + 3, tag.y, tag.width - 3, 20),
                    "M" + i + "  " + mode, centered);
                if (view.StationCount <= 6)
                    GUI.Label(new Rect(tag.x + 3, tag.y + 17, tag.width - 3, 16),
                        string.IsNullOrEmpty(job) ? "—" : job, centered);
            }
            // Scale-aware job labels for all factory sizes.
            float labelWidth = view.PalletCount > 50 ? 24f :
                view.PalletCount > 30 ? 28f : 34f;

            float labelHeight = view.PalletCount > 50 ? 12f :
                view.PalletCount > 30 ? 14f : 17f;

            GUIStyle jobLabelStyle = new GUIStyle(centered)
            {
                fontSize = view.PalletCount > 50 ? 9 :
                    view.PalletCount > 30 ? 11 : 13,

                alignment = TextAnchor.MiddleCenter,
                wordWrap = false
            };

            for (int i = 1; i <= view.PalletCount; i++)
            {
                if (!view.TryPalletLabel(i, out Vector2 pos))
                    continue;

                if (pos.y <= 145f || pos.y >= 510f)
                    continue;

                Rect tag = new Rect(
                    pos.x - labelWidth / 2f,
                    pos.y - labelHeight / 2f,
                    labelWidth,
                    labelHeight
                );

                Fill(
                    tag,
                    new Color(0.07f, 0.13f, 0.18f, 0.88f)
                );

                GUI.Label(tag, "J" + i, jobLabelStyle);
            }
            Fill(new Rect(18, 524, 958, 32), Surface);
            Legend(29, 529, view.ModeColor("IDLE"), "Idle " +
                (view.StationCount - view.BusyCount - view.SetupCount - view.DownCount));
            Legend(162, 529, Accent, "Processing " + view.BusyCount);
            Legend(325, 529, Amber, "Setup " + view.SetupCount);
            Legend(440, 529, view.ModeColor("DOWN"), "Down " + view.DownCount);
            GUI.Label(new Rect(595, 527, 365, 24),
                "Decisions " + (state?.decision_count ?? 0) + "   |   Events " + controller.EventCount,
                rightAligned);
        }

        private void Legend(int x, int y, Color color, string text)
        {
            Fill(new Rect(x, y + 4, 10, 10), color);
            GUI.Label(new Rect(x + 15, y, 150, 21), text, muted);
        }

        private void DrawAnalytics()
        {
            Fill(new Rect(18, 566, 958, 316), Surface);
            GUI.Label(new Rect(30, 575, 465, 29), "PRODUCTION ANALYTICS", section);
            analyticsTab = GUI.Toolbar(new Rect(619, 573, 340, 31), analyticsTab,
                new[] { "Live timeline", "Compare runs" }, button);
            if (analyticsTab == 0) DrawTimeline();
            else DrawComparison();
        }

        private void DrawTimeline()
        {
            var analytics = controller.Analytics;
            float now = Mathf.Max(0, controller.State?.current_time ?? 0);
            var view = controller.factoryView;
            GUI.Label(new Rect(31, 610, 920, 23),
                "Recorded workcell occupancy  ·  Simulation time " + now.ToString("0.00"), muted);
            if (analytics.TraceLimited)
            {
                GUI.Label(new Rect(32, 651, 900, 28),
                    "Trace unavailable: event order or trace storage limit exceeded.", body);
                return;
            }
            float duration = Mathf.Max(1f, now);
            const float chartX = 67f, chartWidth = 830f;
            for (int tick = 0; tick <= 5; tick++)
                GUI.Label(new Rect(30 + chartX + tick * chartWidth / 5f - 24, 636, 48, 20),
                    (duration * tick / 5f).ToString("0.0"), centered);
            float height = Mathf.Max(190f, analytics.Tracks.Count * 26f + 4f);
            timelineScroll = GUI.BeginScrollView(new Rect(30, 657, 930, 187), timelineScroll,
                new Rect(0, 0, 909, height), false, true);
            int row = 0;
            for (int machine = 1; machine <= view.StationCount; machine++)
            {
                string id = "M" + machine;
                if (!analytics.Tracks.TryGetValue(id, out LiveRunAnalytics.MachineTrack track)) continue;
                float y = row++ * 26;
                GUI.Label(new Rect(0, y, 58, 23), id, body);
                Fill(new Rect(chartX, y + 2, chartWidth, 19),
                    new Color(0.18f, 0.25f, 0.32f));
                for (int tick = 1; tick < 5; tick++)
                    Fill(new Rect(chartX + tick * chartWidth / 5f, y + 2, 1, 19),
                        new Color(0.28f, 0.37f, 0.44f));
                foreach (var span in track.Spans)
                    DrawSpan(span.Start, span.End, span.Mode, span.Job, duration, chartX, chartWidth, y);
                if (track.Mode != "IDLE")
                    DrawSpan(track.Start, now, track.Mode, track.Job, duration, chartX, chartWidth, y);
            }
            GUI.EndScrollView();
            GUI.Label(new Rect(31, 849, 925, 22),
                "Hover a segment for machine time. Dark gaps are idle; displayed times follow Python, not wall time.",
                muted);
        }

        private void DrawSpan(float start, float end, string mode, string job,
            float duration, float x, float width, float y)
        {
            float left = Mathf.Clamp01(start / duration);
            float right = Mathf.Clamp01(end / duration);
            if (right <= left) return;
            var rect = new Rect(x + left * width, y + 2, Mathf.Max(1, (right - left) * width - 1), 19);
            Fill(rect, controller.factoryView.ModeColor(mode));
            string label = mode == "DOWN" ? "Down" : job;
            GUI.Label(rect, new GUIContent(rect.width > 28 ? label : "",
                mode + " " + job + "  " + start.ToString("0.00") + " → " + end.ToString("0.00")), segmentLabel);
        }

        private float Value(BridgeMetrics metrics)
        {
            switch (metricIndex)
            {
                case 1: return metrics.total_tardiness;
                case 2: return metrics.mean_flow_time;
                case 3: return metrics.mean_tardiness;
                case 4: return metrics.overall_machine_utilization;
                default: return metrics.makespan;
            }
        }

        private Color SchedulerColor(string scheduler)
        {
            switch (scheduler)
            {
                case "FIFO": return new Color(0.38f, 0.65f, 0.96f);
                case "SPT": return Accent;
                case "EDD": return new Color(0.64f, 0.54f, 0.93f);
                default: return Amber;
            }
        }

        private void DrawComparison()
        {
            var analytics = controller.Analytics;
            var config = controller.State?.configuration ?? analytics.LastCompletedConfiguration;
            var rows = analytics.Compare(config);
            var scenario = config?.scenario;
            string context = scenario == null ? "No configured scenario" :
                scenario.Summary() + " · Seed " + scenario.seed + " · " +
                scenario.job_count + " jobs × " + scenario.machine_count + " machines";
            GUI.Label(new Rect(30, 609, 922, 25), context + " · " + rows.Length + "/4 results", muted);
            metricIndex = GUI.Toolbar(new Rect(30, 638, 930, 29), metricIndex, MetricNames, button);
            if (rows.Length == 0)
            {
                GUI.Label(new Rect(32, 694, 925, 25),
                    "Complete runs using identical scenario settings to populate the comparison.", body);
                return;
            }
            float max = metricIndex == 4 ? 100 : 0.001f;
            foreach (var row in rows) max = Mathf.Max(max, Value(row.Metrics));
            int index = 0;
            string ppo = "";
            foreach (var row in rows)
            {
                float y = 685 + index++ * 36;
                string scheduler = row.Configuration.scheduler;
                GUI.Label(new Rect(35, y, 75, 26), scheduler, body);
                Fill(new Rect(112, y + 4, 735, 22), new Color(0.18f, 0.25f, 0.32f));
                float value = Value(row.Metrics);
                Fill(new Rect(112, y + 4, Mathf.Max(0, Mathf.Clamp01(value / max) * 735), 22),
                    SchedulerColor(scheduler));
                GUI.Label(new Rect(855, y, 96, 26), value.ToString(metricIndex == 4 ? "0.0" : "0.00") +
                    (metricIndex == 4 ? "%" : ""), rightAligned);
                if (scheduler == "PPO")
                    ppo = "  |  " + row.Configuration.model_id +
                        (row.Configuration.deterministic ? " · deterministic" : " · stochastic");
            }
            GUI.Label(new Rect(31, 839, 925, 35),
                "Latest completed run per scheduler; same scenario/seed. Session memory only." + ppo, muted);
        }

        private void DrawConnection()
        {
            GUILayout.Label("Connection", section);
            GUI.enabled = !controller.Connected && !controller.Connecting;
            controller.endpoint = GUILayout.TextField(controller.endpoint, field);
            GUI.enabled = true;
            GUILayout.BeginHorizontal();
            GUI.enabled = !controller.Connected && !controller.Connecting;
            if (GUILayout.Button("Connect", button)) controller.Connect();
            GUI.enabled = controller.Connected || controller.Connecting;
            if (GUILayout.Button("Disconnect", button)) controller.Disconnect();
            GUI.enabled = true;
            Command("Ping", "ping", true);
            GUILayout.EndHorizontal();
            if (GUILayout.Button("Open web dashboard", button)) controller.OpenWebDashboard();
            GUILayout.Label(controller.Message, body);
            GUILayout.Space(8);
        }

        private void DrawScenario()
        {
            GUILayout.Label("Scenario", section);

            bool editable = controller.Connected &&
                !controller.Pending && CanConfigure();

            GUI.enabled = editable;

            GUILayout.Label("Factory difficulty", muted);

            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Easy 10x3", button))
                controller.SelectScale(10, 3);
            if (GUILayout.Button("Medium 25x3", button))
                controller.SelectScale(25, 3);
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Hard 50x5", button))
                controller.SelectScale(50, 5);
            if (GUILayout.Button("Expert 100x5", button))
                controller.SelectScale(100, 5);
            GUILayout.EndHorizontal();

            GUILayout.Label("Scheduling algorithm", muted);

            controller.schedulerIndex = GUILayout.SelectionGrid(
                controller.schedulerIndex,
                controller.schedulers, 4, button);

            GUILayout.BeginHorizontal();

            GUILayout.BeginVertical();
            GUILayout.Label("Seed", muted);
            controller.seedText = GUILayout.TextField(
                controller.seedText, field);
            GUILayout.EndVertical();

            GUILayout.BeginVertical();
            GUILayout.Label("Jobs", muted);
            controller.jobsText = GUILayout.TextField(
                controller.jobsText, field);
            GUILayout.EndVertical();

            GUILayout.BeginVertical();
            GUILayout.Label("Machines", muted);
            controller.machinesText = GUILayout.TextField(
                controller.machinesText, field);
            GUILayout.EndVertical();

            GUILayout.EndHorizontal();

            bool isPpo =
                controller.schedulers[controller.schedulerIndex] == "PPO";

            var compatible = controller.CompatibleModels();

            if (isPpo)
            {
                GUILayout.Label("PPO checkpoint", muted);

                if (compatible.Length == 0)
                {
                    GUILayout.Label(
                        "No PPO model available for this scale.", body);
                }
                else
                {
                    bool valid = System.Array.Exists(compatible,
                        model => model.model_id == controller.modelId);

                    if (!valid && editable)
                        controller.CycleModel(1);

                    GUILayout.BeginHorizontal();

                    if (GUILayout.Button("<", button, GUILayout.Width(30)))
                        controller.CycleModel(-1);

                    GUILayout.Label(controller.modelId, body);

                    if (GUILayout.Button(">", button, GUILayout.Width(30)))
                        controller.CycleModel(1);

                    GUILayout.EndHorizontal();

                    GUILayout.Label(
                        compatible.Length + " compatible checkpoint(s)",
                        muted);
                }
            }

            GUILayout.Label("Robustness scenario", muted);

            GUILayout.BeginHorizontal();

            if (GUILayout.Button("Control", button))
            {
                controller.breakdown = false;
                controller.uncertainty = false;
                controller.setup = false;
            }

            if (GUILayout.Button("Combined", button))
            {
                controller.breakdown = true;
                controller.uncertainty = true;
                controller.setup = true;
            }

            GUILayout.EndHorizontal();

            controller.breakdown = GUILayout.Toggle(
                controller.breakdown, "Machine M1 breakdown (25 - 30)");

            controller.uncertainty = GUILayout.Toggle(
                controller.uncertainty, "Processing uncertainty +/-20%");

            controller.setup = GUILayout.Toggle(
                controller.setup, "Sequence-dependent setup");

            GUI.enabled = editable && (!isPpo || compatible.Length > 0);

            if (GUILayout.Button("Configure scenario", button))
                controller.Configure();

            GUI.enabled = true;
            GUILayout.Space(8);
        }

        private void DrawControls()
        {
            GUILayout.Label("Simulation controls", section);
            string status = controller.Status;
            GUILayout.BeginHorizontal();
            Command("Start", "start", status == "configured");
            Command("Pause", "pause", status == "running");
            Command("Resume", "resume", status == "paused");
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            Command("Step", "step", status == "paused");
            Command("Stop", "stop", status == "running" || status == "paused");
            Command("Reset", "reset", true);
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            Command("Get state", "get_state", true);
            GUILayout.EndHorizontal();
            GUILayout.Label("Requested speed: " + controller.speed.ToString("0.0") + "×  (step cadence)", body);
            controller.speed = Mathf.Round(GUILayout.HorizontalSlider(controller.speed, 0.1f, 20f) * 10f) / 10f;
            GUI.enabled = controller.Connected && !controller.Pending && status != "idle";
            if (GUILayout.Button("Apply speed", button)) controller.SetSpeed();
            GUI.enabled = true;
            if (controller.State != null)
                GUILayout.Label("Server speed: " + controller.State.simulation_speed.ToString("0.0") + "×", muted);
            GUILayout.Space(8);
        }

        private void DrawDecision()
        {
            GUILayout.Label("Scheduling agent", section);
            var decision = controller.LastDecision;
            if (decision == null)
            {
                GUILayout.Label("Waiting for the first scheduling decision.", muted);
                return;
            }
            GUILayout.BeginVertical(card);
            GUILayout.Label(decision.scheduler + "  ·  " + decision.job_id + " → " + decision.machine_id, metric);
            GUILayout.Label("Operation: " + decision.operation_id + " | t = " +
                decision.simulation_time.ToString("0.00"), body);
            if (decision.scheduler == "PPO")
            {
                GUILayout.Label("Action " + decision.action_index + "  |  Valid " +
                    decision.valid_action_count + "  |  Reward " + decision.reward.ToString("0.0000"), muted);
                GUILayout.Label("Live cumulative reward " + decision.cumulative_reward.ToString("0.0000") +
                    "  |  Obs " + (decision.observation?.Length ?? 0), body);
                var mask = decision.action_mask;
                if (mask != null && mask.Length > 0)
                {
                    GUILayout.Label("Action mask  ·  selected (amber), valid (green)", muted);
                    int first = Mathf.Clamp(
                        (decision.action_index / 60) * 60,
                        0, mask.Length - 1);

                    int count = Mathf.Min(mask.Length, first + 60);

                    GUILayout.Label(
                        "Actions " + first + "-" + (count - 1) +
                        " / " + mask.Length, muted);

                    for (int row = first; row < count; row += 10)
                    {
                        GUILayout.BeginHorizontal();
                        for (int col = row; col < Mathf.Min(count, row + 10); col++)
                        {
                            Rect rect = GUILayoutUtility.GetRect(32, 22, GUILayout.ExpandWidth(true));
                            Fill(new Rect(rect.x + 1, rect.y + 1, rect.width - 2, rect.height - 2),
                                col == decision.action_index ? Amber : mask[col] ?
                                    new Color(0.12f, 0.49f, 0.46f) : new Color(0.12f, 0.19f, 0.26f));
                            GUI.Label(rect, col.ToString(), new GUIStyle(muted) {
                                alignment = TextAnchor.MiddleCenter
                            });
                        }
                        GUILayout.EndHorizontal();
                    }
                }
            }
            GUILayout.EndVertical();
        }

        private void DrawMetrics()
        {
            GUILayout.Label("Performance", section);
            GUILayout.BeginHorizontal();
            Readout("Decisions", (controller.State?.decision_count ?? 0).ToString());
            Readout("Machine events", controller.EventCount.ToString());
            GUILayout.EndHorizontal();
            var metrics = controller.Metrics;
            if (metrics == null)
            {
                GUILayout.Label("Final KPIs appear when the run completes.", muted);
                return;
            }
            GUILayout.BeginHorizontal();
            Readout("Makespan", metrics.makespan.ToString("0.00"));
            Readout("Total tardiness", metrics.total_tardiness.ToString("0.00"));
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            Readout("Mean flow time", metrics.mean_flow_time.ToString("0.00"));
            Readout("Utilization", metrics.overall_machine_utilization.ToString("0.0") + "%");
            GUILayout.EndHorizontal();
            GUILayout.Label("Mean tardiness: " + metrics.mean_tardiness.ToString("0.00"), body);
        }

        private void DrawEvents()
        {
            GUILayout.Label("Recent factory events", section);
            foreach (string entry in controller.RecentEvents)
                GUILayout.Label(entry, muted);
            if (controller.RecentEvents.Length == 0)
                GUILayout.Label("No events yet.", muted);
        }

        private void OnGUI()
        {
            if (controller == null || controller.factoryView == null) return;
            InitializeStyles();
            Matrix4x4 oldMatrix = GUI.matrix;
            GUI.matrix = Matrix4x4.Scale(new Vector3(Screen.width / 1440f, Screen.height / 900f, 1));
            DrawTop();
            DrawFactoryOverlay();
            DrawAnalytics();
            if (analyticsTab == 0 && Event.current.type == EventType.Repaint &&
                !string.IsNullOrEmpty(GUI.tooltip))
            {
                Fill(new Rect(30, 845, 930, 28), Background);
                GUI.Label(new Rect(40, 848, 910, 22), GUI.tooltip, muted);
            }
            Fill(new Rect(994, 68, 446, 832), Surface);

            GUILayout.BeginArea(new Rect(1009, 82, 416, 800));
            scroll = GUILayout.BeginScrollView(scroll, false, true);
            DrawConnection();
            DrawScenario();
            DrawControls();
            DrawDecision();
            DrawMetrics();
            DrawEvents();
            GUILayout.EndScrollView();
            GUILayout.EndArea();
            GUI.matrix = oldMatrix;
        }

        private void OnDestroy()
        {
            if (panel != null) Destroy(panel);
            if (control != null) Destroy(control);
            if (selected != null) Destroy(selected);
        }
    }
}
