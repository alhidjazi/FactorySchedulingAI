using System;
using System.Collections.Generic;
using System.Globalization;
using System.Net.Http;
using UnityEngine;

namespace FactorySchedulingAI.Live
{
    public sealed class LiveSimulationController : MonoBehaviour
    {
        public LiveFactoryView factoryView;
        public string endpoint = "ws://127.0.0.1:8000/ws";

        public readonly string[] schedulers = { "PPO", "FIFO", "SPT", "EDD" };
        public int schedulerIndex = 2;
        public string modelId = "protocol_seed42_50k";
        public string seedText = "42";
        public string jobsText = "10";
        public string machinesText = "3";
        public bool breakdown;
        public bool setup;
        public bool uncertainty;
        public float speed = 1f;

        public BridgePayload State { get; private set; }
        public BridgePayload LastDecision { get; private set; }
        public BridgeMetrics Metrics { get; private set; }
        public string Status => State?.status ?? "idle";
        public string Message { get; private set; } = "Connect to the Python server to begin.";
        public bool Connected { get; private set; }
        public bool Connecting { get; private set; }
        public bool Pending => pendingId != null;
        public int EventCount { get; private set; }
        public LiveRunAnalytics Analytics { get; } = new LiveRunAnalytics();
        public string[] RecentEvents => events.ToArray();
        public BridgeModelInfo[] Models { get; private set; } = Array.Empty<BridgeModelInfo>();

        private readonly Queue<string> events = new Queue<string>();
        private BridgeWebSocketClient client;
        private string pendingId;
        private float pendingSince;
        private float connectingSince;
        private string activeRun;
        private int shownJobs = 10;
        private int shownMachines = 3;

        private void Start()
        {
            if (factoryView == null) factoryView = gameObject.AddComponent<LiveFactoryView>();
            factoryView.Build(shownJobs, shownMachines);
            Analytics.ClearTrace(shownMachines);
        }

        public async void Connect()
        {
            if (Connected || Connecting) return;
            if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri uri) ||
                (uri.Scheme != "ws" && uri.Scheme != "wss"))
            {
                Message = "Enter a valid ws:// or wss:// URL.";
                return;
            }

            Disconnect();
            Connecting = true;
            connectingSince = Time.realtimeSinceStartup;
            Message = "Connecting to Python...";
            var connection = new BridgeWebSocketClient();
            client = connection;
            try
            {
                await connection.ConnectAsync(uri);
                if (client != connection) return;
                Message = "Waiting for the protocol handshake...";
                _ = FetchModels(uri, connection);
            }
            catch (Exception exception)
            {
                if (client != connection) return;
                Disconnect();
                Message = "Connection failed: " + exception.Message;
            }
        }

        private async System.Threading.Tasks.Task FetchModels(Uri uri, BridgeWebSocketClient owner)
        {
            try
            {
                var builder = new UriBuilder(uri) {
                    Scheme = uri.Scheme == "wss" ? "https" : "http",
                    Path = "/api/v1/capabilities", Query = ""
                };
                using (var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) })
                {
                    string json = await http.GetStringAsync(builder.Uri);
                    if (client != owner) return;
                    var result = JsonUtility.FromJson<BridgeCapabilities>(json);
                    if (result != null && result.protocol_version == "1.0")
                        Models = result.models ?? Array.Empty<BridgeModelInfo>();
                }
            }
            catch (Exception exception)
            {
                if (client == owner)
                    Debug.LogWarning("Could not fetch model list: " + exception.Message);
            }
        }

        public BridgeModelInfo[] CompatibleModels()
        {
            if (!int.TryParse(jobsText, out int jobs) ||
                !int.TryParse(machinesText, out int machines))
                return Array.Empty<BridgeModelInfo>();

            return Array.FindAll(Models, model =>
                model.job_count == jobs &&
                model.machine_count == machines);
        }

        public void SelectScale(int jobs, int machines)
        {
            jobsText = jobs.ToString(CultureInfo.InvariantCulture);
            machinesText = machines.ToString(CultureInfo.InvariantCulture);

            string preferred = jobs == 10 && machines == 3
                ? "protocol_seed42_50k"
                : "r06_" + jobs + "x" + machines + "_seed44";

            var compatible = CompatibleModels();

            var selected = Array.Find(compatible,
                model => model.model_id == preferred);

            modelId = selected != null
                ? selected.model_id
                : compatible.Length > 0
                    ? compatible[0].model_id
                    : "";

            if (compatible.Length == 0 &&
                schedulers[schedulerIndex] == "PPO")
            {
                schedulerIndex = Array.IndexOf(schedulers, "SPT");
                Message = "No compatible PPO checkpoint. SPT selected.";
            }
        }

        public void CycleModel(int direction)
        {
            var compatible = CompatibleModels();
            if (compatible.Length == 0) return;

            int index = Array.FindIndex(compatible,
                model => model.model_id == modelId);

            index = index < 0 ? 0 :
                (index + direction + compatible.Length) % compatible.Length;

            modelId = compatible[index].model_id;
        }

        public void Disconnect()
        {
            var previous = client;
            client = null;
            previous?.Dispose();
            Connected = false;
            Connecting = false;
            pendingId = null;
            activeRun = null;
            State = null;
            LastDecision = null;
            Metrics = null;
            EventCount = 0;
            events.Clear();
            Models = Array.Empty<BridgeModelInfo>();
            Analytics.ClearTrace(shownMachines);
            Message = "Disconnected. Reconnect to start a new session.";
            // A disconnected session is no longer live. Clear the old visual state.
            if (factoryView != null) factoryView.Build(shownJobs, shownMachines);
        }

        public void Configure()
        {
            string scheduler = schedulers[Mathf.Clamp(schedulerIndex, 0, schedulers.Length - 1)];
            if (!int.TryParse(seedText, NumberStyles.Integer, CultureInfo.InvariantCulture, out int seed) ||
                seed < 0)
            {
                Message = "Seed must be an integer between 0 and 2147483647.";
                return;
            }

            if (!int.TryParse(jobsText, out int jobs) || jobs < 1 || jobs > 100 ||
                !int.TryParse(machinesText, out int machines) || machines < 1 || machines > 20)
            {
                Message = "Scenario limits: 1–100 jobs and 1–20 machines.";
                return;
            }

            if (scheduler == "PPO")
            {
                var selected = Array.Find(CompatibleModels(),
                    model => model.model_id == modelId.Trim());

                if (selected == null)
                {
                    Message = "Select a compatible PPO checkpoint for " +
                        jobs + "x" + machines + ".";
                    return;
                }
            }

            Send("configure", BridgeJson.Configure(scheduler,
                string.IsNullOrWhiteSpace(modelId) ? "protocol_seed42_50k" : modelId.Trim(),
                seed, jobs, machines, speed, uncertainty ? 0.20f : 0f, breakdown, setup));
        }

        public void OpenWebDashboard()
        {
            if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri uri) ||
                (uri.Scheme != "ws" && uri.Scheme != "wss"))
            {
                Message = "Enter a valid WebSocket endpoint first.";
                return;
            }
            var url = new UriBuilder(uri) {
                Scheme = uri.Scheme == "wss" ? "https" : "http",
                Path = "/dashboard", Query = "", Fragment = ""
            };
            Application.OpenURL(url.Uri.AbsoluteUri);
        }

        public void SetSpeed()
        {
            Send("set_speed", "{\"simulation_speed\":" + BridgeJson.Number(speed) + "}");
        }

        public async void Send(string type, string payload = "{}")
        {
            if (!Connected || Pending || client == null) return;
            var owner = client;
            string id = Guid.NewGuid().ToString("N");
            pendingId = id;
            pendingSince = Time.realtimeSinceStartup;
            Message = "Sending " + type + "...";
            try
            {
                await owner.SendAsync(BridgeJson.Command(type, id, payload));
            }
            catch (Exception exception)
            {
                if (client != owner) return;
                pendingId = null;
                Message = "Send failed: " + exception.Message;
            }
        }

        private void AddEvent(string text)
        {
            events.Enqueue(text);
            while (events.Count > 8) events.Dequeue();
        }

        private void ClearRun()
        {
            activeRun = null;
            LastDecision = null;
            Metrics = null;
            EventCount = 0;
            events.Clear();
            Analytics.ClearTrace(shownMachines);
        }

        private void ApplyState(BridgePayload state)
        {
            State = state;
            if (state.configuration?.scenario != null &&
                state.configuration.scenario.job_count > 0 && state.configuration.scenario.machine_count > 0)
            {
                shownJobs = state.configuration.scenario.job_count;
                shownMachines = state.configuration.scenario.machine_count;
            }

            bool newRun = !string.IsNullOrEmpty(state.run_id) && activeRun != state.run_id;
            if (newRun)
            {
                ClearRun();
                activeRun = state.run_id;
                factoryView.Build(shownJobs, shownMachines);
            }
            factoryView.AnimateProcessing = state.status == "running";
            if (state.status == "completed" && state.metrics != null)
                Metrics = state.metrics;
            if (state.status == "error" && !string.IsNullOrEmpty(state.error_message))
                Message = state.error_message;
        }

        private void Handle(BridgeEnvelope envelope)
        {
            BridgePayload payload = envelope.payload;
            bool correlated = pendingId != null && envelope.request_id == pendingId;
            if (correlated) pendingId = null;

            switch (envelope.type)
            {
                case "connected":
                    Connected = true;
                    Connecting = false;
                    ApplyState(payload);
                    Message = "Connected · protocol " + envelope.protocol_version;
                    break;
                case "configured":
                    ClearRun();
                    ApplyState(payload);
                    Analytics.ClearTrace(shownMachines);
                    factoryView.Build(shownJobs, shownMachines);
                    Message = "Scenario configured. Select Start.";
                    break;
                case "ack":
                    if (payload.command == "reset")
                    {
                        ClearRun();
                        factoryView.Build(shownJobs, shownMachines);
                    }
                    ApplyState(payload);
                    Message = payload.command + " acknowledged";
                    break;
                case "state_update":
                    ApplyState(payload);
                    if (correlated) Message = "State refreshed.";
                    break;
                case "agent_decision":
                    if (payload.run_id != activeRun) break;
                    LastDecision = payload;
                    break;
                case "machine_event":
                    if (payload.run_id != activeRun) break;
                    EventCount++;
                    Analytics.Record(payload);
                    factoryView.ApplyMachineEvent(payload);
                    AddEvent((payload.machine_id ?? "Factory") + "  " +
                        (payload.@event ?? "event").Replace("_", " ") + "  " + (payload.job_id ?? ""));
                    break;
                case "kpi_update":
                    if (payload.run_id == activeRun) Metrics = payload.metrics;
                    break;
                case "run_completed":
                    ApplyState(payload);
                    Analytics.Finish(payload, EventCount);
                    factoryView.Complete();
                    Message = "Simulation completed successfully.";
                    AddEvent("Run completed");
                    break;
                case "error":
                    Message = (payload.code ?? "ERROR") + ": " + payload.message;
                    AddEvent(Message);
                    break;
                case "pong":
                    Message = "Python server responded.";
                    break;
            }
        }

        private void Update()
        {
            var owner = client;
            if (owner == null) return;

            // Leave time for rendering even when several events arrive together.
            for (int index = 0; index < 240 && owner.TryReceive(out string raw); index++)
            {
                try { Handle(BridgeJson.Parse(raw)); }
                catch (Exception exception)
                {
                    Message = "Protocol message error: " + exception.Message;
                    Debug.LogError(Message + "\n" + raw);
                }
            }

            if (owner.TryError(out string error))
            {
                Disconnect();
                Message = "Connection error: " + error;
                return;
            }
            if (owner.IsDisconnected)
            {
                Disconnect();
                Message = "Python server disconnected.";
                return;
            }

            if (Connecting && Time.realtimeSinceStartup - connectingSince > 15f)
            {
                Disconnect();
                Message = "Connection handshake timed out.";
                return;
            }

            if (Pending && Time.realtimeSinceStartup - pendingSince > 15f)
            {
                // Do not retry a timed-out mutation: the server might have executed it.
                Disconnect();
                Message = "Command timed out. Reconnect for a fresh session.";
            }
        }

        private void OnDestroy()
        {
            client?.Dispose();
            client = null;
        }
    }
}
