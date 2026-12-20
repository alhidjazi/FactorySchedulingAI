using System;
using System.Globalization;
using System.Text;
using UnityEngine;

namespace FactorySchedulingAI.Live
{
    [Serializable]
    public sealed class BridgeEnvelope
    {
        public string type;
        public string protocol_version;
        public string request_id;
        public BridgePayload payload;
    }

    [Serializable]
    public sealed class BridgePayload
    {
        // State, acknowledgements and terminal messages.
        public string run_id;
        public string status;
        public string command;
        public bool simulation_ready;
        public float current_time;
        public float simulation_speed;
        public int step_count;
        public int decision_count;
        public bool is_active;
        public bool is_finished;
        public string error_message;
        public BridgeConfiguration configuration;
        public BridgeMetrics metrics;

        // Decisions and machine events (same envelope, different payload fields).
        public string scheduler;
        public string job_id;
        public string operation_id;
        public string machine_id;
        public string @event;
        public float time;
        public float simulation_time;
        public int action_index;
        public int valid_action_count;
        public bool[] action_mask;
        public float[] observation;
        public float reward;
        public float cumulative_reward;
        public string code;
        public string message;
    }

    [Serializable]
    public sealed class BridgeConfiguration
    {
        public string scheduler;
        public string model_id;
        public bool deterministic;
        public float simulation_speed;
        public BridgeScenario scenario;
    }

    [Serializable]
    public sealed class BridgeScenario
    {
        public string scenario_id;
        public int seed;
        public int job_count;
        public int machine_count;
        public int min_operations;
        public int max_operations;
        public int min_processing_time;
        public int max_processing_time;
        public float max_release_time;
        public float due_date_factor;
        public float processing_time_uncertainty;
        public BridgeBreakdown breakdown;
        public BridgeSetup setup;

        public bool HasBreakdown => breakdown != null && breakdown.repair_time > 0f;
        public bool HasSetup => setup != null && setup.family_count >= 2;

        // Scenario identity, not the scenario's display name or playback speed.
        public string ComparisonKey()
        {
            return string.Join("|", new[] {
                seed.ToString(CultureInfo.InvariantCulture),
                job_count.ToString(CultureInfo.InvariantCulture),
                machine_count.ToString(CultureInfo.InvariantCulture),
                min_operations.ToString(CultureInfo.InvariantCulture),
                max_operations.ToString(CultureInfo.InvariantCulture),
                min_processing_time.ToString(CultureInfo.InvariantCulture),
                max_processing_time.ToString(CultureInfo.InvariantCulture),
                BridgeJson.Number(max_release_time),
                BridgeJson.Number(due_date_factor),
                BridgeJson.Number(processing_time_uncertainty),
                HasBreakdown ? breakdown.machine_id + ":" +
                    BridgeJson.Number(breakdown.breakdown_time) + ":" +
                    BridgeJson.Number(breakdown.repair_time) : "-",
                HasSetup ? setup.family_count.ToString(CultureInfo.InvariantCulture) + ":" +
                    BridgeJson.Number(setup.time_scale) : "-"
            });
        }

        public string Summary()
        {
            var features = new System.Collections.Generic.List<string>();
            if (HasBreakdown) features.Add("Breakdown");
            if (processing_time_uncertainty > 0f) features.Add("Uncertainty");
            if (HasSetup) features.Add("Setup");
            return features.Count == 0 ? "Standard" : string.Join(" + ", features);
        }
    }

    [Serializable]
    public sealed class BridgeBreakdown
    {
        public string machine_id;
        public float breakdown_time;
        public float repair_time;
    }

    [Serializable]
    public sealed class BridgeSetup
    {
        public int family_count;
        public float time_scale;
    }

    [Serializable]
    public sealed class BridgeMetrics
    {
        public float makespan;
        public float mean_flow_time;
        public float total_tardiness;
        public float mean_tardiness;
        public float overall_machine_utilization;
    }

    [Serializable]
    public sealed class BridgeModelInfo
    {
        public string model_id;
        public int job_count;
        public int machine_count;
        public int best_timestep;
    }

    [Serializable]
    public sealed class BridgeCapabilities
    {
        public string protocol_version;
        public bool live_simulation_supported;
        public BridgeModelInfo[] models;
    }

    public static class BridgeJson
    {
        public static BridgeEnvelope Parse(string json)
        {
            var envelope = JsonUtility.FromJson<BridgeEnvelope>(json);
            if (envelope == null || envelope.payload == null ||
                string.IsNullOrEmpty(envelope.type) || envelope.protocol_version != "1.0")
                throw new FormatException("Invalid bridge message or protocol version.");
            return envelope;
        }

        public static string Quote(string value)
        {
            var builder = new StringBuilder("\"");
            foreach (char c in value ?? "")
            {
                switch (c)
                {
                    case '"': builder.Append("\\\""); break;
                    case '\\': builder.Append("\\\\"); break;
                    case '\n': builder.Append("\\n"); break;
                    case '\r': builder.Append("\\r"); break;
                    case '\t': builder.Append("\\t"); break;
                    default:
                        if (c < 32)
                            builder.Append("\\u").Append(((int)c).ToString("x4"));
                        else
                            builder.Append(c);
                        break;
                }
            }
            return builder.Append('"').ToString();
        }

        public static string Number(float value)
        {
            if (float.IsNaN(value) || float.IsInfinity(value))
                throw new ArgumentOutOfRangeException(nameof(value));
            return value.ToString("R", CultureInfo.InvariantCulture);
        }

        public static string Command(string type, string requestId, string payload = "{}")
        {
            return "{\"type\":" + Quote(type) + ",\"protocol_version\":\"1.0\"," +
                "\"request_id\":" + Quote(requestId) + ",\"payload\":" + payload + "}";
        }

        // Explicit JSON allows optional robustness sections to be genuinely omitted.
        public static string Configure(string scheduler, string model, int seed, int jobs,
            int machines, float speed, float uncertainty, bool breakdown, bool setup)
        {
            string scenario = "{\"scenario_id\":" + Quote("unity_" + jobs + "x" + machines)
                + ",\"seed\":" + seed + ",\"job_count\":" + jobs
                + ",\"machine_count\":" + machines
                + ",\"processing_time_uncertainty\":" + Number(uncertainty);
            int releaseWindow = jobs <= 10 ? 20 :
                jobs <= 25 ? 30 : jobs <= 50 ? 60 : 120;

            scenario += ",\"max_release_time\":" + releaseWindow;

            if (breakdown)
                scenario += ",\"breakdown\":{\"machine_id\":\"M1\",\"breakdown_time\":25,\"repair_time\":5}";
            if (setup)
                scenario += ",\"setup\":{\"family_count\":3,\"time_scale\":1}";
            return "{\"scheduler\":" + Quote(scheduler) + ",\"model_id\":" + Quote(model)
                + ",\"deterministic\":true,\"simulation_speed\":" + Number(speed)
                + ",\"scenario\":" + scenario + "}}";
        }
    }
}
