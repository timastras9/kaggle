// Cloudflare Pages Function - Get metrics for a specific session
export async function onRequestGet(context) {
  const { env, params } = context;
  const sessionId = params.sessionId;

  const headers = {
    'Access-Control-Allow-Origin': '*',
    'Content-Type': 'application/json'
  };

  try {
    if (!env.METRICS_KV) {
      return new Response(JSON.stringify({ error: 'KV not configured' }), {
        status: 500,
        headers
      });
    }

    // Get all epoch data for this session
    const list = await env.METRICS_KV.list({ prefix: `${sessionId}:epoch:` });
    const epochs = [];

    for (const key of list.keys) {
      const data = await env.METRICS_KV.get(key.name, 'json');
      if (data) {
        epochs.push(data);
      }
    }

    // Sort by epoch number
    epochs.sort((a, b) => a.epoch - b.epoch);

    // Also get session summary if available
    const sessionData = await env.METRICS_KV.get(`session:${sessionId}`, 'json');

    return new Response(JSON.stringify({
      sessionId,
      session: sessionData,
      epochs
    }), {
      status: 200,
      headers
    });
  } catch (err) {
    return new Response(JSON.stringify({ error: err.message }), {
      status: 500,
      headers
    });
  }
}
