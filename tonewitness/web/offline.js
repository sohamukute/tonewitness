// Keeps every file of the page from the first visit on, so that it works in a hall without reception. The network comes first, so a new catalogue is taken when there is one;
// only the pieces of sound are taken from the store at once: their names hold what is in them, so they never change.
self.addEventListener("install", e => { self.skipWaiting(); e.waitUntil(caches.open("tonewitness").then(store => store.addAll(["./", "worker.js", "core.wasm", "catalogue.json"]))); });
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET" || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith((async () => {
    const store = await caches.open("tonewitness"), kept = () => store.match(e.request, {ignoreSearch: true});
    if (e.request.url.includes("/pieces/")) { const r = await kept(); if (r) return r; }
    try { const r = await fetch(e.request); if (r.ok) await store.put(e.request, r.clone()); return r; }
    catch (error) { const r = await kept(); if (r) return r; throw error; }
  })());
});
