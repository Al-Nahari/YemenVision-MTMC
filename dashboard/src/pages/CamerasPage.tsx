import { useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';
import { api, ApiError, type Camera } from '../api';
import { useDashboardData } from '../useDashboardData';
import { EmptyState, Panel, PageHeading } from '../components/ui';

const EMPTY_FORM = {
  id: '',
  zone: '',
  direction: 'ثنائي',
  active: true,
  stream_url: '',
};

export default function CamerasPage() {
  const { cameras, refresh } = useDashboardData();
  const [form, setForm] = useState(EMPTY_FORM);
  const [sourceType, setSourceType] = useState('rtsp');
  const [showPhoneGuide, setShowPhoneGuide] = useState(false);
  const [error, setError] = useState('');
  const [authIssue, setAuthIssue] = useState(false);
  const [message, setMessage] = useState('');
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testMessage, setTestMessage] = useState('');
  const [testOk, setTestOk] = useState<boolean | null>(null);
  const [editing, setEditing] = useState<Camera | null>(null);
  const [editForm, setEditForm] = useState({ zone: '', direction: '', active: true, stream_url: '' });
  const [actionError, setActionError] = useState('');
  const [actionBusy, setActionBusy] = useState(false);

  const update = (key: keyof typeof EMPTY_FORM, value: string | boolean) => {
    setForm((current) => ({ ...current, [key]: value }));
  };

  const testSource = async () => {
    if (!form.stream_url.trim()) {
      setTestOk(false);
      setTestMessage('أدخل مصدر الكاميرا أولاً.');
      return;
    }
    setTesting(true);
    setTestMessage('جارٍ فتح المصدر وقراءة أول إطار...');
    setTestOk(null);
    try {
      const result = await api.testCamera(form.stream_url.trim());
      setTestOk(result.ok);
      setTestMessage(result.ok
        ? `${result.message} — ${result.width}×${result.height}${result.fps ? ` · ${result.fps} FPS` : ''}`
        : result.message);
    } catch (err) {
      setTestOk(false);
      setTestMessage(err instanceof ApiError ? err.message : 'تعذّر اختبار المصدر.');
    } finally {
      setTesting(false);
    }
  };

  const addCamera = async (event: FormEvent) => {
    event.preventDefault();
    setError('');
    setAuthIssue(false);
    setMessage('');
    setSaving(true);
    try {
      await api.createCamera({
        ...form,
        stream_url: form.stream_url || null,
      });
      setMessage('تم حفظ الكاميرا في الباكاند.');
      setForm(EMPTY_FORM);
      await refresh();
    } catch (err) {
      const status = err instanceof ApiError ? err.status : 0;
      setAuthIssue(status === 401);
      setError(
        status === 409
          ? 'معرّف الكاميرا موجود مسبقاً.'
          : status === 401
            ? 'مفتاح API مفقود أو غير صالح.'
            : `تعذّر حفظ الكاميرا (HTTP ${status || 'اتصال'}). تحقق من تشغيل الباكاند ومفتاح API.`,
      );
    } finally {
      setSaving(false);
    }
  };

  const openEditor = (camera: Camera) => {
    setActionError('');
    setEditing(camera);
    setEditForm({
      zone: camera.zone || '',
      direction: camera.direction || '',
      active: camera.active,
      stream_url: camera.stream_url || '',
    });
  };

  const saveEdit = async (event: FormEvent) => {
    event.preventDefault();
    if (!editing) return;
    setActionBusy(true);
    setActionError('');
    try {
      await api.updateCamera(editing.id, {
        zone: editForm.zone || null,
        direction: editForm.direction || null,
        active: editForm.active,
        stream_url: editForm.stream_url || null,
      });
      setMessage('تم تحديث بيانات الكاميرا.');
      setEditing(null);
      await refresh();
    } catch (err) {
      setActionError(err instanceof ApiError ? err.message : 'تعذّر تحديث الكاميرا.');
    } finally {
      setActionBusy(false);
    }
  };

  const removeCamera = async (camera: Camera) => {
    if (!window.confirm(`حذف الكاميرا "${camera.id}"؟ ستبقى السجلات التاريخية المرتبطة بها.`)) return;
    setActionBusy(true);
    setActionError('');
    try {
      const result = await api.deleteCamera(camera.id);
      setMessage(`تم حذف الكاميرا. السجلات التاريخية محفوظة: ${result.historical_rows_kept.events} حدث، ${result.historical_rows_kept.tracklets} تتبّع.`);
      setEditing(null);
      await refresh();
    } catch (err) {
      setActionError(err instanceof ApiError ? err.message : 'تعذّر حذف الكاميرا.');
    } finally {
      setActionBusy(false);
    }
  };

  return (
    <Panel>
      <PageHeading
        title="إدارة الكاميرات الحقيقية"
        subtitle="الكاميرات المسجلة والمفعّلة في قاعدة البيانات المركزية"
      />

      <form onSubmit={(event) => void addCamera(event)} className="mb-8 grid grid-cols-1 gap-4 rounded-2xl border border-slate-800 bg-slate-950 p-5 md:grid-cols-2">
        <label className="space-y-2 text-xs text-slate-300">
          معرّف الكاميرا
          <input
            name="cameraId"
            required
            pattern="[A-Za-z0-9_-]{1,64}"
            placeholder="cam_sana_01"
            className="field"
            value={form.id}
            onChange={(event) => update('id', event.target.value)}
          />
        </label>
        <label className="space-y-2 text-xs text-slate-300">
          المنطقة
          <input
            name="cameraZone"
            placeholder="شارع صنعاء"
            className="field"
            value={form.zone}
            onChange={(event) => update('zone', event.target.value)}
          />
        </label>
        <label className="space-y-2 text-xs text-slate-300">
          نوع مصدر الكاميرا
          <select
            className="field"
            value={sourceType}
            onChange={(event) => {
              const type = event.target.value;
              setSourceType(type);
              const examples: Record<string, string> = {
                rtsp: 'rtsp://user:password@192.168.1.50:554/stream',
                http: 'http://192.168.1.50:8080/video',
                usb: 'usb://0',
                phone: 'http://192.168.1.20:8080/video',
                adb: 'adb://8080/video',
              };
              update('stream_url', examples[type] || '');
              setTestMessage('');
              setTestOk(null);
            }}
          >
            <option value="rtsp">كاميرا مراقبة / NVR — RTSP</option>
            <option value="http">بث HTTP / MJPEG / HLS</option>
            <option value="usb">كاميرا USB أو WebCam متصلة بالكمبيوتر</option>
            <option value="phone">هاتف عبر الشبكة — IP Camera</option>
            <option value="adb">هاتف عبر USB — ADB port-forward</option>
          </select>
          <span className="block text-[11px] leading-relaxed text-slate-500">اختر النوع ليظهر مثال جاهز، ثم استبدل العنوان ببيانات كاميرتك.</span>
          {(sourceType === 'phone' || sourceType === 'adb') && (
            <button type="button" className="text-right text-xs font-bold text-cyan-300 underline decoration-cyan-500/40 underline-offset-4" onClick={() => setShowPhoneGuide((current) => !current)}>
              {showPhoneGuide ? 'إخفاء تعليمات الهاتف' : 'عرض تعليمات تشغيل كاميرا الهاتف'}
            </button>
          )}
        </label>
        {showPhoneGuide && (sourceType === 'phone' || sourceType === 'adb') && (
          <div className="rounded-xl border border-cyan-500/20 bg-cyan-500/5 p-4 text-xs leading-6 text-slate-300 md:col-span-2">
            <p className="mb-2 font-bold text-cyan-300">الهاتف ليس مصدراً للبث تلقائياً</p>
            <p>ثبت تطبيق IP Webcam أو أي تطبيق موثوق يقدم MJPEG/RTSP، وافتحه وامنحه صلاحية الكاميرا والميكروفون ثم اضغط Start server.</p>
            {sourceType === 'adb' ? (
              <>
                <p className="mt-2">فعّل USB debugging ثم شغّل الأمر التالي في PowerShell من مجلد المشروع:</p>
                <code dir="ltr" className="mt-1 block rounded-lg bg-slate-950 p-2 font-mono text-emerald-300">powershell -ExecutionPolicy Bypass -File .\tools\start_phone_camera.ps1</code>
                <p className="mt-2">بعد ظهور رسالة النجاح استخدم:</p>
                <code dir="ltr" className="block rounded-lg bg-slate-950 p-2 font-mono text-blue-300">adb://8080/video</code>
              </>
            ) : (
              <p className="mt-2">اجعل الهاتف والكمبيوتر على نفس الشبكة، ثم أدخل رابط الفيديو الذي يعرضه التطبيق، مثل <b dir="ltr">http://192.168.1.20:8080/video</b>.</p>
            )}
          </div>
        )}
        <label className="space-y-2 text-xs text-slate-300">
          رابط أو مصدر الكاميرا
          <input
            name="cameraStream"
            dir="ltr"
            placeholder="rtsp://... أو http://... أو usb://0 أو adb://8080"
            className="field"
            value={form.stream_url}
            onChange={(event) => { update('stream_url', event.target.value); setTestMessage(''); setTestOk(null); }}
          />
          <span className="block text-[11px] leading-relaxed text-slate-500">USB: <b dir="ltr">usb://0</b> · هاتف ADB: <b dir="ltr">adb://8080</b> · يجب أن يكون المصدر متاحاً للـ Backend.</span>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" onClick={() => void testSource()} disabled={testing || !form.stream_url.trim()} className="rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-2 text-xs font-bold text-cyan-300 hover:bg-cyan-500/20 disabled:opacity-40">
              {testing ? 'جارٍ الاختبار...' : 'اختبار الاتصال الآن'}
            </button>
            {testMessage && <span className={`text-xs ${testOk ? 'text-emerald-300' : testOk === false ? 'text-rose-300' : 'text-slate-400'}`}>{testMessage}</span>}
          </div>
        </label>
        <label className="space-y-2 text-xs text-slate-300">
          اتجاه الحركة
          <input
            name="cameraDirection"
            placeholder="ثنائي"
            className="field"
            value={form.direction}
            onChange={(event) => update('direction', event.target.value)}
          />
        </label>
        {error && (
          <div className="space-y-2 md:col-span-2">
            <p className="text-sm text-rose-400">{error}</p>
            {authIssue && (
              <Link to="/settings" className="inline-block rounded-lg bg-amber-500 px-3 py-1.5 text-sm font-bold text-slate-950">
                اضبط مفتاح API من الإعدادات
              </Link>
            )}
          </div>
        )}
        {message && <p className="text-sm text-emerald-400 md:col-span-2">{message}</p>}
        <button type="submit" disabled={saving} className="primary-btn md:col-span-2">
          {saving ? 'جارٍ الحفظ...' : 'إضافة الكاميرا'}
        </button>
      </form>

      <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
        {cameras.map((camera) => (
          <div key={camera.id} className="space-y-4 rounded-2xl border border-slate-800 bg-slate-950/80 p-5 shadow-lg">
            <div className="flex items-center justify-between">
              <span className="font-mono text-sm font-bold text-white">{camera.id}</span>
              <span className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-2.5 py-1 text-xs font-semibold text-emerald-400">
                {camera.active ? 'مفعلة' : 'متوقفة'}
              </span>
            </div>
            <div className="space-y-1 text-xs text-slate-400">
              <p>المنطقة: <span className="text-slate-200">{camera.zone || 'غير محددة'}</span></p>
              <p>الاتجاه: <span className="text-slate-200">{camera.direction || 'ثنائي'}</span></p>
              <p>البث: <span className="text-slate-200">{camera.stream_url ? 'مُعرّف' : 'غير مُعرّف'}</span></p>
            </div>
            <div className="flex gap-2 border-t border-slate-800 pt-3">
              <button
                type="button"
                className="flex-1 rounded-lg bg-blue-600 px-3 py-2 text-xs font-bold text-white hover:bg-blue-500"
                onClick={() => openEditor(camera)}
              >
                تعديل
              </button>
              <button
                type="button"
                className="flex-1 rounded-lg bg-rose-600 px-3 py-2 text-xs font-bold text-white hover:bg-rose-500"
                onClick={() => void removeCamera(camera)}
              >
                حذف
              </button>
            </div>
          </div>
        ))}
        {cameras.length === 0 && (
          <div className="col-span-full">
            <EmptyState>لا توجد كاميرات مسجلة بعد. أضف كاميرا من النموذج أعلاه، أو قُم برفع فيديو وسيُنشأ معرّف تلقائي عند الرفع.</EmptyState>
          </div>
        )}
      </div>

      {editing && (
        <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/80 p-4" onClick={() => setEditing(null)}>
          <form
            className="w-full max-w-lg space-y-4 rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl"
            onClick={(event) => event.stopPropagation()}
            onSubmit={(event) => void saveEdit(event)}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-bold text-white">تعديل الكاميرا</h3>
              <span className="font-mono text-xs text-blue-400" dir="ltr">{editing.id}</span>
            </div>
            <label className="block space-y-2 text-xs text-slate-300">
              المنطقة
              <input
                className="field"
                value={editForm.zone}
                onChange={(event) => setEditForm((current) => ({ ...current, zone: event.target.value }))}
              />
            </label>
            <label className="block space-y-2 text-xs text-slate-300">
              الاتجاه
              <input
                className="field"
                value={editForm.direction}
                onChange={(event) => setEditForm((current) => ({ ...current, direction: event.target.value }))}
              />
            </label>
            <label className="block space-y-2 text-xs text-slate-300">
              رابط البث RTSP/HTTP
              <input
                className="field"
                dir="ltr"
                value={editForm.stream_url}
                onChange={(event) => setEditForm((current) => ({ ...current, stream_url: event.target.value }))}
              />
            </label>
            <label className="flex items-center gap-2 text-sm text-slate-300">
              <input
                type="checkbox"
                checked={editForm.active}
                onChange={(event) => setEditForm((current) => ({ ...current, active: event.target.checked }))}
              />
              الكاميرا مفعّلة
            </label>
            {actionError && <p className="rounded-lg bg-rose-500/10 p-3 text-sm text-rose-300">{actionError}</p>}
            <div className="flex gap-2 pt-2">
              <button type="submit" disabled={actionBusy} className="primary-btn flex-1">
                {actionBusy ? 'جارٍ الحفظ...' : 'حفظ التعديلات'}
              </button>
              <button type="button" className="rounded-xl border border-slate-700 px-4 py-2 text-sm" onClick={() => setEditing(null)}>
                إلغاء
              </button>
            </div>
          </form>
        </div>
      )}
    </Panel>
  );
}
