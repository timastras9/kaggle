// Cloudflare Pages Function - List all sessions
export async function onRequestGet(context) {
  const { env } = context;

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

    // List all session keys
    const list = await env.METRICS_KV.list({ prefix: 'session:' });
    const sessions = [];

    for (const key of list.keys) {
      const data = await env.METRICS_KV.get(key.name, 'json');
      if (data) {
        sessions.push(data);
      }
    }

    // Sort by most recent first
    sessions.sort((a, b) => new Date(b.startTime || 0) - new Date(a.startTime || 0));

    return new Response(JSON.stringify({ sessions }), {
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
