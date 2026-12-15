using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace FactorySchedulingAI.Live
{
    // No Unity API calls on the socket thread. The MonoBehaviour drains this queue.
    public sealed class BridgeWebSocketClient : IDisposable
    {
        private readonly ClientWebSocket socket = new ClientWebSocket();
        private readonly CancellationTokenSource lifetime = new CancellationTokenSource();
        private readonly CancellationToken token;
        private readonly SemaphoreSlim sendGate = new SemaphoreSlim(1, 1);
        private readonly ConcurrentQueue<string> inbox = new ConcurrentQueue<string>();
        private readonly ConcurrentQueue<string> errors = new ConcurrentQueue<string>();
        private const int MaxMessageBytes = 1024 * 1024;
        private const int MaxPendingMessages = 8192;
        private int disposed;
        private int disconnected;

        public BridgeWebSocketClient() { token = lifetime.Token; }
        public bool IsDisconnected => Volatile.Read(ref disconnected) != 0;
        public bool TryReceive(out string message) => inbox.TryDequeue(out message);
        public bool TryError(out string error) => errors.TryDequeue(out error);

        public async Task ConnectAsync(Uri endpoint)
        {
            using (var timeout = CancellationTokenSource.CreateLinkedTokenSource(token))
            {
                timeout.CancelAfter(TimeSpan.FromSeconds(10));
                await socket.ConnectAsync(endpoint, timeout.Token).ConfigureAwait(false);
            }
            _ = ReceiveLoopAsync();
        }

        public async Task SendAsync(string json)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(json);
            await sendGate.WaitAsync(token).ConfigureAwait(false);
            try
            {
                if (socket.State != WebSocketState.Open)
                    throw new InvalidOperationException("Socket is not connected.");
                await socket.SendAsync(new ArraySegment<byte>(bytes),
                    WebSocketMessageType.Text, true, token).ConfigureAwait(false);
            }
            finally { sendGate.Release(); }
        }

        private async Task ReceiveLoopAsync()
        {
            var buffer = new byte[8192];
            try
            {
                using (var message = new MemoryStream())
                {
                    while (!token.IsCancellationRequested &&
                           socket.State == WebSocketState.Open)
                    {
                        var part = await socket.ReceiveAsync(
                            new ArraySegment<byte>(buffer), token).ConfigureAwait(false);
                        if (part.MessageType == WebSocketMessageType.Close)
                            break;
                        if (part.MessageType != WebSocketMessageType.Text)
                            throw new InvalidDataException("Expected a text WebSocket message.");
                        if (message.Length + part.Count > MaxMessageBytes)
                            throw new InvalidDataException("Bridge message exceeded the size limit.");
                        message.Write(buffer, 0, part.Count);
                        if (!part.EndOfMessage)
                            continue;
                        if (inbox.Count >= MaxPendingMessages)
                            throw new InvalidDataException("Unity cannot keep up with the event stream.");
                        inbox.Enqueue(new UTF8Encoding(false, true).GetString(message.ToArray()));
                        message.SetLength(0);
                    }
                }
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { }
            catch (Exception exception)
            {
                if (!token.IsCancellationRequested)
                    errors.Enqueue(exception.Message);
            }
            finally
            {
                Interlocked.Exchange(ref disconnected, 1);
            }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref disposed, 1) != 0)
                return;
            lifetime.Cancel();
            socket.Abort();
            socket.Dispose();
            lifetime.Dispose();
            Interlocked.Exchange(ref disconnected, 1);
            // Do not dispose the semaphore while a pending send may still release it.
        }
    }
}
