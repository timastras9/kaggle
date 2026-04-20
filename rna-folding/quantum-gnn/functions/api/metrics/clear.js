// Cloudflare Pages Function - Clear all metrics data
export async function onRequestPost(context) {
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

    // List all keys
    const list = await env.METRICS_KV.list();
    let deleted = 0;

    // Delete each key
    for (const key of list.keys) {
      await env.METRICS_KV.delete(key.name);
      deleted++;
    }

    return new Response(JSON.stringify({
      success: true,
      deleted: deleted,
      message: `Cleared ${deleted} keys from KV storage`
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
