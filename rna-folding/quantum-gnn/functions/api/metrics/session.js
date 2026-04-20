// Cloudflare Pages Function - Handle session summary
export async function onRequestPost(context) {
  const { request, env } = context;

  const headers = {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Content-Type': 'application/json'
  };

  try {
    const data = await request.json();

    if (!data.sessionId) {
      return new Response(JSON.stringify({ error: 'Missing sessionId' }), {
        status: 400,
        headers
      });
    }

    // Store session summary in KV
    if (env.METRICS_KV) {
      const key = `session:${data.sessionId}`;
      await env.METRICS_KV.put(key, JSON.stringify(data), {
        expirationTtl: 86400 * 90 // 90 days
      });
    }

    return new Response(JSON.stringify({
      success: true,
      message: `Session ${data.sessionId} saved`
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

export async function onRequestOptions() {
  return new Response(null, {
    headers: {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'POST, GET, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type'
    }
  });
}
