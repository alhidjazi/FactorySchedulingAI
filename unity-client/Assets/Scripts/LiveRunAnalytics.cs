using System;
using System.Collections.Generic;

namespace FactorySchedulingAI.Live
{
    // Reconstruct presentation spans from the event stream, never from wall-clock time.
    public sealed class LiveRunAnalytics
    {
        public sealed class Span
        {
            public float Start;
            public float End;
            public string Mode;
            public string Job;
        }

        public sealed class MachineTrack
        {
            public string Mode = "IDLE";
            public string Job = "";
            public string SuspendedMode = "IDLE";
            public string SuspendedJob = "";
            public float Start;
            public readonly List<Span> Spans = new List<Span>();
        }

        public sealed class CompletedRun
        {
            public string RunId;
            public BridgeConfiguration Configuration;
            public BridgeMetrics Metrics;
            public int Decisions;
            public int Events;
        }

        private const int MaxSpans = 20000;
        private const int MaxResults = 80;
        private int spanCount;
        private readonly Dictionary<string, MachineTrack> tracks =
            new Dictionary<string, MachineTrack>();
        private readonly List<CompletedRun> results = new List<CompletedRun>();

        public bool TraceLimited { get; private set; }
        public IReadOnlyDictionary<string, MachineTrack> Tracks => tracks;
        public int ResultCount => results.Count;
        public BridgeConfiguration LastCompletedConfiguration =>
            results.Count == 0 ? null : results[results.Count - 1].Configuration;

        public void ClearTrace(int machineCount)
        {
            tracks.Clear();
            spanCount = 0;
            TraceLimited = false;
            for (int i = 1; i <= machineCount; i++)
                tracks["M" + i] = new MachineTrack();
        }

        private void Change(MachineTrack track, float time, string mode, string job)
        {
            if (float.IsNaN(time) || float.IsInfinity(time) || time < track.Start - 0.0001f)
            {
                TraceLimited = true;
                return;
            }
            time = Math.Max(track.Start, time);
            if (track.Mode != "IDLE" && time > track.Start && !TraceLimited)
            {
                if (spanCount == MaxSpans) TraceLimited = true;
                else
                {
                    track.Spans.Add(new Span {
                        Start = track.Start, End = time, Mode = track.Mode, Job = track.Job,
                    });
                    spanCount++;
                }
            }
            track.Start = time;
            track.Mode = mode;
            track.Job = job ?? "";
        }

        public void Record(BridgePayload value)
        {
            if (value == null || string.IsNullOrEmpty(value.machine_id) ||
                !tracks.TryGetValue(value.machine_id, out MachineTrack track))
                return;

            switch (value.@event)
            {
                case "operation_started":
                case "setup_started":
                    string mode = value.@event == "operation_started" ? "BUSY" : "SETUP";
                    if (track.Mode == "DOWN")
                    {
                        track.SuspendedMode = mode;
                        track.SuspendedJob = value.job_id ?? "";
                    }
                    else Change(track, value.time, mode, value.job_id);
                    break;
                case "operation_completed":
                case "setup_completed":
                    if (track.Mode == "DOWN")
                    {
                        track.SuspendedMode = "IDLE";
                        track.SuspendedJob = "";
                    }
                    else Change(track, value.time, "IDLE", "");
                    break;
                case "machine_breakdown":
                case "repair_started":
                    if (track.Mode != "DOWN")
                    {
                        track.SuspendedMode = track.Mode;
                        track.SuspendedJob = track.Job;
                        Change(track, value.time, "DOWN", track.Job);
                    }
                    break;
                case "repair_completed":
                    if (track.Mode == "DOWN")
                        Change(track, value.time, track.SuspendedMode, track.SuspendedJob);
                    break;
            }
        }

        public void Finish(BridgePayload state, int events)
        {
            if (state?.status != "completed" || state.metrics == null ||
                state.configuration?.scenario == null || string.IsNullOrEmpty(state.run_id))
                return;
            if (results.Exists(item => item.RunId == state.run_id)) return;
            results.Add(new CompletedRun {
                RunId = state.run_id, Configuration = state.configuration,
                Metrics = state.metrics, Decisions = state.decision_count, Events = events,
            });
            if (results.Count > MaxResults) results.RemoveAt(0);
        }

        public CompletedRun[] Compare(BridgeConfiguration configuration)
        {
            var scenario = configuration?.scenario;
            if (scenario == null) return Array.Empty<CompletedRun>();
            string key = scenario.ComparisonKey();
            var latest = new Dictionary<string, CompletedRun>();
            for (int i = results.Count - 1; i >= 0; i--)
            {
                var item = results[i];
                string scheduler = item.Configuration.scheduler;
                if (!string.IsNullOrEmpty(scheduler) && !latest.ContainsKey(scheduler) &&
                    item.Configuration.scenario.ComparisonKey() == key)
                    latest[scheduler] = item;
            }
            var ordered = new List<CompletedRun>();
            foreach (string scheduler in new[] { "FIFO", "SPT", "EDD", "PPO" })
                if (latest.TryGetValue(scheduler, out CompletedRun run)) ordered.Add(run);
            return ordered.ToArray();
        }
    }
}
