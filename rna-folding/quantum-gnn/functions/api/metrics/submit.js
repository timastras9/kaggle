// Cloudflare Pages Function - Handle metrics submission
export async function onRequestPost(context) {
  const { request, env } = context;

  // CORS headers
  const headers = {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Content-Type': 'application/json'
  };

  try {
    const data = await request.json();

    // Validate required fields
    if (!data.sessionId || data.epoch === undefined) {
      return new Response(JSON.stringify({ error: 'Missing sessionId or epoch' }), {
        status: 400,
        headers
      });
    }

    // Store in KV if available
    if (env.METRICS_KV) {
      const key = `${data.sessionId}:epoch:${data.epoch}`;
      await env.METRICS_KV.put(key, JSON.stringify(data), {
        expirationTtl: 86400 * 30 // 30 days
      });
    }

    return new Response(JSON.stringify({
      success: true,
      message: `Epoch ${data.epoch} recorded for session ${data.sessionId}`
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

// Handle CORS preflight
export async function onRequestOptions() {
  return new Response(null, {
    headers: {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type'
    }
  });
}
