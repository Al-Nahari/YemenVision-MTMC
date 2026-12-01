import { useEffect, useState } from 'react';
import { api, type ModelStatus } from '../api';
import { EmptyState, PageHeading, Panel } from '../components/ui';

function formatBytes(bytes: number): string {
  if (bytes === 0) return '—';
  const k = 1024;
  const sizes = ['بايت', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

function ModelStatusBadge({ valid }: { valid: boolean }) {
  return (
    <span className={`whitespace-nowrap rounded-full border px-2.5 py-0.5 text-xs font-bold ${
      valid
        ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-400'
        : 'border-rose-500/30 bg-rose-500/10 text-rose-400'
    }`}>
      {valid ? 'صالح' : 'غير صالح'}
    </span>
  );
}

function IssueBadge({ level, message }: { level: string; message: string }) {
  const colors = {
    ERROR: 'border-rose-500/30 bg-rose-500/10 text-rose-400',
    WARNING: 'border-amber-500/30 bg-amber-500/10 text-amber-400',
  };
  return (
    <span className={`rounded border px-2 py-0.5 text-xs font-medium ${colors[level as keyof typeof colors] || colors.WARNING}`}>
      {level === 'ERROR' ? '❌' : '⚠️'} {message}
    </span>
  );
}

export default function ModelsPage() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api.modelStatus()
      .then(setStatus)
      .catch(() => setError('فشل جلب حالة النماذج'))
      .finally(() => setLoading(false));
  }, []);

  const accelerator = status?.accelerator;
  const gpuName = (accelerator?.gpu_name as string) || 'غير متوفر';
  const device = (accelerator?.device as string) || 'cpu';

  return (
    <div className="animate-fadeIn space-y-6">
      <Panel>
        <PageHeading
          title="إدارة النماذج الذكية"
          subtitle="أوزان نماذج YOLOv11 و ReID المُفعّلة في النظام"
        />

        {/* النظام والـ GPU */}
        <div className="mb-6 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
            <p className="text-xs text-slate-400">النموذج النشط</p>
            <p className="mt-1 font-mono text-sm font-bold text-white">
              {status?.active_version || '—'}
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
            <p className="text-xs text-slate-400">جهاز المعالجة</p>
            <p className={`mt-1 font-mono text-sm font-bold ${
              device.startsWith('cuda') ? 'text-emerald-400' :
              device === 'mps' ? 'text-blue-400' : 'text-amber-400'
            }`}>
              {device.toUpperCase()} {device.startsWith('cuda') && `(${gpuName})`}
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
            <p className="text-xs text-slate-400">موقع النماذج</p>
            <p className="mt-1 font-mono text-xs text-slate-300 truncate">
              {status?.models_dir || '—'}
            </p>
          </div>
        </div>

        {/* قائمة النماذج */}
        <div className="space-y-4">
          {loading ? (
            <div className="py-12 text-center">
              <div className="inline-block h-8 w-8 animate-spin rounded-full border-2 border-blue-500 border-t-transparent" />
              <p className="mt-3 text-sm text-slate-400">جاري تحميل النماذج...</p>
            </div>
          ) : error ? (
            <EmptyState>{error}</EmptyState>
          ) : status?.records && status.records.length > 0 ? (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {status.records.map((record) => (
                <div
                  key={record.path}
                  className="space-y-3 rounded-2xl border border-slate-800 bg-slate-950/80 p-5 transition hover:border-slate-700"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      <h3 className="truncate font-mono text-sm font-bold text-white">
                        {record.path.split('/').pop()}
                      </h3>
                      <p className="mt-1 text-xs text-slate-400 capitalize">
                        {record.kind.replace(/_/g, ' ')}
                      </p>
                    </div>
                    <ModelStatusBadge valid={record.valid} />
                  </div>

                  <div className="flex flex-wrap gap-2 text-xs">
                    <span className="rounded bg-slate-800 px-2 py-1 text-slate-400">
                      {formatBytes((record as typeof record & { size_bytes?: number }).size_bytes || 0)}
                    </span>
                    {record.metadata && 'num_classes' in record.metadata && (
                      <span className="rounded bg-blue-500/10 px-2 py-1 text-blue-400">
                        {String(record.metadata.num_classes)} classes
                      </span>
                    )}
                    {record.metadata && 'backbone' in record.metadata && Boolean(record.metadata.backbone) && (
                      <span className="rounded bg-purple-500/10 px-2 py-1 text-purple-400">
                        {String(record.metadata.backbone)}
                      </span>
                    )}
                  </div>

                  {record.issues.length > 0 && (
                    <div className="flex flex-wrap gap-2 pt-2">
                      {record.issues.map((issue, i) => (
                        <IssueBadge key={i} level={issue.level} message={issue.message} />
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <EmptyState>لا توجد نماذج في مجلد النماذج</EmptyState>
          )}
        </div>
      </Panel>

      {/* معلومات إضافية */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Panel>
          <h3 className="mb-3 text-lg font-bold text-white">معلومات النظام</h3>
          <div className="space-y-2 text-sm">
            <div className="flex justify-between rounded-lg bg-slate-800/50 px-3 py-2">
              <span className="text-slate-400">إصدار Torch</span>
              <span className="font-mono text-blue-400">
                {accelerator?.torch_version as string || '—'}
              </span>
            </div>
            <div className="flex justify-between rounded-lg bg-slate-800/50 px-3 py-2">
              <span className="text-slate-400">CUDA</span>
              <span className="font-mono text-emerald-400">
                {(accelerator?.cuda_available as boolean) ? 'متاح' : 'غير متاح'}
              </span>
            </div>
            <div className="flex justify-between rounded-lg bg-slate-800/50 px-3 py-2">
              <span className="text-slate-400">الإصدار</span>
              <span className="font-mono text-slate-300">
                v0.2.0
              </span>
            </div>
          </div>
        </Panel>

        <Panel>
          <h3 className="mb-3 text-lg font-bold text-white">دليل النماذج</h3>
          <div className="space-y-3 text-sm text-slate-400">
            <p className="rounded-lg border border-blue-500/20 bg-blue-500/5 p-3 text-blue-300">
              <strong className="text-blue-400">detector_best.pt</strong> — النموذج الرئيسي (40MB) للكشف عن المركبات
            </p>
            <p className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3 text-emerald-300">
              <strong className="text-emerald-400">reid_best.pt</strong> — استخراج المتجهات البصرية لإعادة التعرف
            </p>
            <p className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-3 text-amber-300">
              <strong className="text-amber-400">vehicle_attributes.pt</strong> — تصنيف نوع المركبة
            </p>
          </div>
        </Panel>
      </div>
    </div>
  );
}
