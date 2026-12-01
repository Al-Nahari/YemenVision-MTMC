import { useCallback, useEffect, useState } from 'react';
import { api, ApiError, type Camera, type ProcessedVideo } from '../api';
import { EmptyState, PageHeading, Panel, formatDateTime } from '../components/ui';

const PAGE_SIZE = 24;

function formatSize(bytes: number): string {
  if (!bytes) return '—';
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDuration(seconds: number): string {
  if (!seconds) return '—';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function VideoThumbnail({ video, onClick }: { video: ProcessedVideo; onClick: () => void }) {
  // Create a visual thumbnail with gradient and play button overlay
  return (
    <button
      type="button"
      onClick={onClick}
      className="group relative block h-48 w-full overflow-hidden rounded-xl bg-gradient-to-br from-slate-800 via-slate-900 to-slate-950"
      aria-label={`تشغيل ${video.original_name}`}
    >
      {/* Real first-frame preview from the processed video */}
      <video
        src={api.mediaUrl(video.video_url)}
        muted
        playsInline
        preload="metadata"
        aria-hidden="true"
        className="absolute inset-0 h-full w-full object-cover opacity-75 transition duration-500 group-hover:scale-105 group-hover:opacity-90"
      />
      {/* Readability overlay over the preview */}
      <div className="absolute inset-0 bg-gradient-to-t from-slate-950/90 via-slate-950/20 to-slate-950/30" />
      <div className="absolute inset-0 bg-gradient-to-br from-blue-600/10 via-transparent to-indigo-600/10 opacity-0 transition-opacity group-hover:opacity-100" />

      {/* Center play button with glow effect */}
      <div className="absolute inset-0 flex items-center justify-center">
        <div className="flex h-16 w-16 items-center justify-center rounded-full bg-white/10 backdrop-blur-sm transition-all group-hover:scale-110 group-hover:bg-white/20">
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-blue-600/90 shadow-lg shadow-blue-500/30 transition-transform group-hover:scale-105">
            <svg className="h-5 w-5 text-white ml-0.5" fill="currentColor" viewBox="0 0 24 24">
              <path d="M8 5v14l11-7z" />
            </svg>
          </div>
        </div>
      </div>

      {/* Duration badge */}
      {video.duration_seconds > 0 && (
        <span className="absolute bottom-3 left-3 rounded-lg bg-black/70 px-2 py-1 text-xs font-medium text-white backdrop-blur-sm">
          {formatDuration(video.duration_seconds)}
        </span>
      )}

      {/* Frames badge */}
      <span className="absolute bottom-3 right-3 rounded-lg bg-black/70 px-2 py-1 text-xs font-medium text-slate-300 backdrop-blur-sm">
        {video.frames_processed} إطار
      </span>

      {/* Source indicator */}
      <span className={`absolute top-3 left-3 rounded-lg px-2 py-1 text-xs font-medium backdrop-blur-sm ${
        video.source === 'legacy'
          ? 'bg-amber-500/20 text-amber-300'
          : 'bg-emerald-500/20 text-emerald-300'
      }`}>
        {video.source === 'legacy' ? 'أرشيف قديم' : 'مُعالج'}
      </span>

      {/* Hover overlay effect */}
      <div className="absolute inset-0 bg-gradient-to-t from-black/60 via-transparent to-transparent opacity-0 transition-opacity group-hover:opacity-100" />
    </button>
  );
}

export default function VideosPage() {
  const [videos, setVideos] = useState<ProcessedVideo[]>([]);
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const [search, setSearch] = useState('');
  const [cameraId, setCameraId] = useState('');
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<ProcessedVideo | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    const [videoRows, cameraRows] = await Promise.all([
      api.videos({ search, camera_id: cameraId, limit: PAGE_SIZE, offset }),
      api.cameras(),
    ]);
    setVideos(videoRows);
    setCameras(cameraRows);
    setLoading(false);
  }, [search, cameraId, offset]);

  useEffect(() => { void load(); }, [load]);

  const removeVideo = async (video: ProcessedVideo) => {
    if (!window.confirm(`حذف الفيديو "${video.original_name}" نهائياً من الأرشيف؟`)) return;
    setBusy(true);
    setError('');
    try {
      await api.deleteVideo(video.id);
      setSelected(null);
      await load();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'تعذّر حذف الفيديو.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6 animate-fadeIn">
      <PageHeading
        title="أرشيف الفيديو المعالج"
        subtitle="تصفّح جميع الفيديوهات التي تم رفعها ومعالجتها، وافتحها أو نزّلها في أي وقت."
        badge={`${videos.length} في هذه الصفحة`}
      />

      <Panel>
        <form
          className="grid grid-cols-1 gap-3 md:grid-cols-[1fr_220px_auto]"
          onSubmit={(event) => {
            event.preventDefault();
            setOffset(0);
            setSearch(searchInput.trim());
          }}
        >
          <input
            className="field"
            value={searchInput}
            onChange={(event) => setSearchInput(event.target.value)}
            placeholder="ابحث باسم الفيديو أو معرّفه"
            aria-label="بحث في الفيديوهات"
          />
          <select
            className="field"
            value={cameraId}
            onChange={(event) => { setCameraId(event.target.value); setOffset(0); }}
            aria-label="تصفية حسب الكاميرا"
          >
            <option value="">كل الكاميرات</option>
            {cameras.map((camera) => (
              <option key={camera.id} value={camera.id}>{camera.zone || camera.id}</option>
            ))}
          </select>
          <button className="primary-btn" type="submit">بحث</button>
        </form>
        {error && <p className="mt-3 rounded-lg bg-rose-500/10 p-3 text-sm text-rose-300">{error}</p>}
      </Panel>

      {!loading && videos.length === 0 ? (
        <Panel><EmptyState>لا توجد فيديوهات مطابقة. ارفع فيديو من صفحة المراقبة الحية أولاً.</EmptyState></Panel>
      ) : (
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {videos.map((video) => (
            <div key={video.id} className="group overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/50 transition-all hover:border-slate-700 hover:shadow-xl hover:shadow-blue-500/5">
              <VideoThumbnail video={video} onClick={() => setSelected(video)} />
              <div className="space-y-3 p-4">
                <div className="truncate text-sm font-semibold text-white" title={video.original_name}>{video.original_name}</div>
                <div className="flex flex-wrap gap-2 text-xs">
                  <span className="rounded-lg bg-blue-500/10 px-2.5 py-1 text-blue-300 truncate max-w-[100px]">{video.camera_id || 'بدون كاميرا'}</span>
                  <span className="rounded-lg bg-emerald-500/10 px-2.5 py-1 text-emerald-300">{video.plate_count} لوحة</span>
                  <span className="rounded-lg bg-slate-800 px-2.5 py-1 text-slate-400">{formatSize(video.file_size)}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-xs text-slate-500">{formatDateTime(video.created_at)}</span>
                  <span className="text-xs text-slate-400">{formatDuration(video.duration_seconds)}</span>
                </div>
                <div className="flex gap-2 pt-1">
                  <button type="button" className="flex-1 rounded-lg bg-blue-600/90 py-2 text-sm font-bold text-white transition hover:bg-blue-500" onClick={() => setSelected(video)}>تشغيل</button>
                  <a
                    className="flex items-center rounded-lg border border-slate-700 px-3 py-2 text-sm text-slate-200 transition hover:bg-slate-800"
                    href={api.mediaUrl(video.video_url)}
                    download={video.original_name}
                    target="_blank"
                    rel="noreferrer"
                    title="تنزيل الفيديو"
                  >
                    <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                    </svg>
                  </a>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="flex items-center justify-between gap-3">
        <button
          className="rounded-xl border border-slate-700 px-4 py-2 text-sm disabled:opacity-40 hover:bg-slate-800 transition"
          disabled={offset === 0}
          onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
        >
          السابق
        </button>
        <span className="text-xs text-slate-500">الصفحة {Math.floor(offset / PAGE_SIZE) + 1}</span>
        <button
          className="rounded-xl border border-slate-700 px-4 py-2 text-sm disabled:opacity-40 hover:bg-slate-800 transition"
          disabled={videos.length < PAGE_SIZE}
          onClick={() => setOffset(offset + PAGE_SIZE)}
        >
          التالي
        </button>
      </div>

      {/* Video Player Modal */}
      {selected && (
        <div
          className="fixed inset-0 z-[70] flex items-center justify-center bg-black/90 backdrop-blur-md p-4 animate-fadeIn"
          onClick={() => setSelected(null)}
        >
          <div
            className="relative w-full max-w-5xl rounded-2xl overflow-hidden shadow-2xl shadow-black/50"
            onClick={(event) => event.stopPropagation()}
          >
            {/* Close button */}
            <button
              className="absolute top-4 left-4 z-10 rounded-full bg-black/50 p-2 text-white transition hover:bg-black/70 hover:scale-110"
              onClick={() => setSelected(null)}
            >
              <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>

            {/* Video info header */}
            <div className="absolute top-0 left-0 right-0 z-10 bg-gradient-to-b from-black/80 via-black/40 to-transparent p-4 pt-6">
              <h3 className="truncate text-lg font-bold text-white">{selected.original_name}</h3>
              <div className="mt-1 flex flex-wrap items-center gap-3 text-xs text-slate-300">
                <span className="flex items-center gap-1">
                  <svg className="h-3.5 w-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
                  </svg>
                  {selected.frames_processed} إطار
                </span>
                <span className="flex items-center gap-1">
                  <svg className="h-3.5 w-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  {formatDuration(selected.duration_seconds)}
                </span>
                <span className="flex items-center gap-1">
                  <svg className="h-3.5 w-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                  </svg>
                  {selected.plate_count} لوحة
                </span>
                <span className="rounded bg-blue-500/20 px-2 py-0.5 text-blue-300">{selected.camera_id || 'بدون كاميرا'}</span>
              </div>
            </div>

            {/* Video player */}
            <video
              key={selected.id}
              className="w-full aspect-video bg-black"
              src={api.mediaUrl(selected.video_url)}
              controls
              autoPlay
              playsInline
            >
              متصفحك لا يدعم تشغيل الفيديو.
            </video>

            {/* Footer actions */}
            <div className="flex items-center justify-between gap-4 border-t border-slate-800 bg-slate-900/95 p-4 text-xs">
              <span className="text-slate-400">{formatDateTime(selected.created_at)} · {formatSize(selected.file_size)}</span>
              <div className="flex gap-2">
                <a
                  className="flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-white transition hover:bg-blue-500"
                  href={api.mediaUrl(selected.video_url)}
                  download={selected.original_name}
                  target="_blank"
                  rel="noreferrer"
                >
                  <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                  </svg>
                  تنزيل
                </a>
                <button
                  className="flex items-center gap-2 rounded-lg bg-rose-600 px-4 py-2 text-white transition hover:bg-rose-500 disabled:opacity-50"
                  disabled={busy}
                  onClick={() => void removeVideo(selected)}
                >
                  <svg className="h-4 w-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                  </svg>
                  {busy ? 'جاري الحذف...' : 'حذف'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
