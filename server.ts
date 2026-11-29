import 'dotenv/config';
import express, {type Request, type Response} from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {GoogleGenAI} from '@google/genai';
import {
  AI_AGE_OPTIONS,
  AI_VOICE_OPTIONS,
  EFFECT_PRESETS,
  PRICING_PLANS,
  type EffectTier,
  type PricingPlanId,
} from './src/types/effects.ts';
import {LIVE_WALLPAPER_PRESETS} from './src/types/liveWallpapers.ts';

const PORT = 3000;
const VIDEO_MODEL = 'gemini-omni-1.2-flash';
const WALLPAPER_MODEL = 'gemini-nano-banana-2.1';
const CAPTION_MODEL = 'gemini-4-hydrogen';
const ALLOWED_IMAGE_MIMES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

const VIDEO_CACHE_DIR = path.resolve(os.tmpdir(), 'effectvibes_videos');
fs.mkdirSync(VIDEO_CACHE_DIR, {recursive: true});

const TIER_RANK: Record<EffectTier, number> = {
  normal: 1,
  rare: 2,
  ultra: 3,
};

type JobKind = 'video' | 'wallpaper' | 'live-wallpaper';

interface VideoJob {
  jobId: string;
  kind: JobKind;
  interactionId: string;
  effectId: string;
  effectLabel: string;
  tier: EffectTier;
  priceGhs: number;
  safeEffectSlug: string;
  status: 'processing' | 'completed' | 'failed';
  prompt: string;
  imageBytes: string;
  mimeType: string;
  fileExt: string;
  outputMimeType: string;
  resolutionIndex: number;
  filePath?: string;
  caption?: string;
  error?: string;
  unlocked: boolean;
  durationSeconds: number;
  resolution: string;
  createdAt: number;
}

interface UnlockPass {
  token: string;
  planId: PricingPlanId;
  maxTier: EffectTier | 'all';
  remainingCredits: number; // -1 for unlimited
  unlimitedUntil: number | null;
  transactionId: string;
  customerName: string;
  whatsappNumber: string;
  createdAt: number;
}

const jobs = new Map<string, VideoJob>();
const passes = new Map<string, UnlockPass>();
const usedTransactions = new Map<string, string>();
const PASSES_STORE_PATH = path.resolve(VIDEO_CACHE_DIR, 'passes.json');

function loadPassesFromDisk() {
  try {
    if (!fs.existsSync(PASSES_STORE_PATH)) return;
    const raw = JSON.parse(fs.readFileSync(PASSES_STORE_PATH, 'utf8')) as {
      passes?: UnlockPass[];
    };
    if (Array.isArray(raw.passes)) {
      for (const p of raw.passes) {
        if (p?.token && p?.transactionId) {
          passes.set(p.token, p);
          usedTransactions.set(p.transactionId, p.token);
        }
      }
    }
  } catch {
    // Ignore corrupt passes store
  }
}

async function persistPassesToDisk() {
  try {
    const data = JSON.stringify({passes: Array.from(passes.values())});
    await fs.promises.writeFile(PASSES_STORE_PATH, data);
  } catch {
    // Non-fatal persistence error
  }
}

loadPassesFromDisk();

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('Google AI Studio API key is not configured in Settings > Secrets.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function canPassUnlockTier(pass: UnlockPass, requiredTier: EffectTier): boolean {
  if (pass.maxTier === 'all') {
    return pass.unlimitedUntil !== null && Date.now() < pass.unlimitedUntil;
  }
  if (pass.remainingCredits <= 0) return false;
  return TIER_RANK[pass.maxTier] >= TIER_RANK[requiredTier];
}

function consumePassForTier(pass: UnlockPass, requiredTier: EffectTier): boolean {
  if (!canPassUnlockTier(pass, requiredTier)) return false;
  if (pass.maxTier === 'all') return true;
  pass.remainingCredits -= 1;
  void persistPassesToDisk();
  return true;
}

interface PromptOptions {
  effectId: string;
  promptText: string;
  faceKeep: boolean;
  voiceStyle: string;
  backgroundChange: string;
  outfitChange: string;
  ageMode: string;
  glowUp: boolean;
  mode?: JobKind;
}

function buildCinematicPrompt(opts: PromptOptions): {
  prompt: string;
  effectId: string;
  effectLabel: string;
  tier: EffectTier;
  priceGhs: number;
  safeEffectSlug: string;
} {
  const preset =
    EFFECT_PRESETS.find((item) => item.id === opts.effectId) ??
    LIVE_WALLPAPER_PRESETS.find((item) => item.id === opts.effectId);
  const trimmedCustom = opts.promptText.trim();
  const mode: JobKind = opts.mode ?? 'video';

  const effectLabel =
    preset && preset.id !== 'custom'
      ? preset.label
      : trimmedCustom.slice(0, 42) || (mode === 'live-wallpaper' ? 'Custom Live Wallpaper' : mode === 'wallpaper' ? 'Custom 4K Wallpaper' : 'Custom Effect');

  let tier: EffectTier = preset?.tier ?? 'normal';
  let priceGhs = preset?.priceGhs ?? 5;

  if (mode === 'live-wallpaper') {
    tier = 'ultra';
    priceGhs = 20;
  } else if (mode === 'wallpaper') {
    tier = preset && preset.tier !== 'normal' ? 'rare' : 'normal';
    priceGhs = tier === 'rare' ? 10 : 5;
  }

  const effectDescription =
    preset && preset.id !== 'custom'
      ? trimmedCustom
        ? `${preset.promptHint}. User direction: ${trimmedCustom}`
        : preset.promptHint
      : trimmedCustom || 'Cinematic viral portrait transformation';

  const voicePreset = AI_VOICE_OPTIONS.find((v) => v.id === opts.voiceStyle);
  const agePreset = AI_AGE_OPTIONS.find((a) => a.id === opts.ageMode);

  const lines: string[] = [
    mode === 'wallpaper'
      ? `Create a vertical 9:16 Ultra 4K HD mobile phone wallpaper portrait artwork starring the person from the reference photo.`
      : mode === 'live-wallpaper'
        ? `Animate the reference portrait into a seamless looping vertical 9:16 Ultra 4K HD mobile phone Live Wallpaper video that stays mesmerizing in continuous motion.`
        : `Animate the reference portrait into a vertical 9:16 Ultra 4K cinematic realistic 3D video.`,
    opts.faceKeep
      ? `Strictly preserve the exact face, identical facial structure, same eyes, same joyful smile, same skin tone, and authentic likeness.`
      : `Keep strong visual continuity with the subject in the reference portrait.`,
    `Main Effect: ${effectDescription}.`,
  ];

  if (opts.backgroundChange.trim()) {
    lines.push(`Background environment: ${opts.backgroundChange.trim()}.`);
  }
  if (opts.outfitChange.trim()) {
    lines.push(`Outfit and wardrobe: ${opts.outfitChange.trim()}.`);
  }
  if (agePreset && agePreset.id !== 'keep') {
    lines.push(`Age transformation: ${agePreset.label} while preserving core facial identity.`);
  }
  if (opts.glowUp) {
    lines.push(
      `Beauty & Lighting: radiant AI glow-up with smooth cinematic skin, luminous catchlights in the eyes, and flattering studio rim light.`,
    );
  }
  if (mode !== 'wallpaper' && voicePreset) {
    lines.push(`Audio & Rhythm: ${voicePreset.label} matching the motion energy.`);
  }

  if (mode === 'wallpaper') {
    lines.push(
      `Composition & Quality: Edge-to-edge 9:16 lock screen framing with clean headroom at the top for clock widgets, Ultra 4K HD hyper-detailed realistic 3D photography, glowing ambient particles, zero text or watermarks.`,
    );
  } else if (mode === 'live-wallpaper') {
    lines.push(
      `Camera & Quality: Smooth seamless ambient loop suitable for a phone home screen live wallpaper, Ultra 4K HD crisp detail, realistic 3D volumetric depth, luminous floating glowing particles, fluid atmospheric motion.`,
    );
  } else {
    lines.push(
      `Camera & Quality: Ultra 4K HD crisp detail, realistic 3D volumetric depth, slow smooth camera push-in, luminous floating glowing particles, trending viral TikTok video style, fluid lifelike motion.`,
    );
  }

  const safeEffectSlug =
    effectLabel
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '') || 'media';

  return {
    prompt: lines.join(' '),
    effectId: preset?.id ?? 'custom',
    effectLabel,
    tier,
    priceGhs,
    safeEffectSlug,
  };
}

function resolveConfinedPath(fileName: string): string {
  const target = path.resolve(VIDEO_CACHE_DIR, fileName);
  if (!target.startsWith(VIDEO_CACHE_DIR + path.sep)) {
    throw new Error('Invalid file path');
  }
  return target;
}

async function persistJobMeta(job: VideoJob) {
  const metaPath = resolveConfinedPath(`${job.jobId}.meta.json`);
  const meta = {
    jobId: job.jobId,
    kind: job.kind,
    effectId: job.effectId,
    effectLabel: job.effectLabel,
    tier: job.tier,
    priceGhs: job.priceGhs,
    safeEffectSlug: job.safeEffectSlug,
    fileExt: job.fileExt,
    outputMimeType: job.outputMimeType,
    unlocked: job.unlocked,
    durationSeconds: job.durationSeconds,
    resolution: job.resolution,
    caption: job.caption ?? '',
    createdAt: job.createdAt,
  };
  await fs.promises.writeFile(metaPath, JSON.stringify(meta));
}

async function loadJobFromDisk(jobId: string): Promise<VideoJob | null> {
  const metaPath = resolveConfinedPath(`${jobId}.meta.json`);

  let meta: Partial<VideoJob> = {};
  if (fs.existsSync(metaPath)) {
    try {
      meta = JSON.parse(await fs.promises.readFile(metaPath, 'utf8'));
    } catch {
      meta = {};
    }
  }

  const ext = meta.fileExt || (meta.kind === 'wallpaper' ? 'png' : 'mp4');
  const mediaPath = resolveConfinedPath(`${jobId}.${ext}`);
  const fallbackMp4 = resolveConfinedPath(`${jobId}.mp4`);
  const existingPath = fs.existsSync(mediaPath)
    ? mediaPath
    : fs.existsSync(fallbackMp4)
      ? fallbackMp4
      : null;
  if (!existingPath) return null;

  const job: VideoJob = {
    jobId,
    kind: meta.kind ?? 'video',
    interactionId: '',
    effectId: meta.effectId ?? 'custom',
    effectLabel: meta.effectLabel ?? 'EffectVibes',
    tier: meta.tier ?? 'normal',
    priceGhs: meta.priceGhs ?? 5,
    safeEffectSlug: meta.safeEffectSlug ?? 'media',
    status: 'completed',
    prompt: '',
    imageBytes: '',
    mimeType: 'image/jpeg',
    fileExt: existingPath.endsWith('.mp4') ? 'mp4' : ext,
    outputMimeType:
      meta.outputMimeType ??
      (existingPath.endsWith('.mp4') ? 'video/mp4' : ext === 'jpg' ? 'image/jpeg' : 'image/png'),
    resolutionIndex: 0,
    filePath: existingPath,
    caption: meta.caption ?? '',
    unlocked: Boolean(meta.unlocked),
    durationSeconds: meta.durationSeconds ?? 10,
    resolution: meta.resolution ?? '4k',
    createdAt: meta.createdAt ?? Date.now(),
  };
  jobs.set(jobId, job);
  return job;
}

function isAllowedGoogleVideoUri(uri: string): boolean {
  try {
    const parsed = new URL(uri);
    if (parsed.protocol !== 'https:') return false;
    return (
      parsed.hostname === 'generativelanguage.googleapis.com' ||
      parsed.hostname.endsWith('.googleapis.com')
    );
  } catch {
    return false;
  }
}

function formatGeminiError(err: unknown): {status: number; message: string} {
  const rawMessage = err instanceof Error ? err.message : String(err);
  const lower = rawMessage.toLowerCase();

  if (lower.includes('api_key_invalid') || lower.includes('api key not valid') || lower.includes('401')) {
    return {
      status: 400,
      message: 'Your Google AI Studio API key appears invalid. Please check Settings > Secrets.',
    };
  }
  if (lower.includes('permission_denied') || lower.includes('403')) {
    return {
      status: 403,
      message:
        'Permission denied for AI video generation. Please ensure a billing-enabled Google AI Studio API key is set in Settings > Secrets.',
    };
  }
  if (lower.includes('resource_exhausted') || lower.includes('429') || lower.includes('quota')) {
    return {
      status: 429,
      message:
        'AI video quota exceeded on the configured API key. Please check billing/quota in Settings > Secrets.',
    };
  }
  return {status: 500, message: rawMessage || 'Video generation failed'};
}

interface InteractionVideoResult {
  id: string;
  status: string;
  errors?: Array<{
    code?: string;
    message?: string;
  }>;
  output_video?: {
    data?: string;
    uri?: string;
    mime_type?: string;
  } | null;
}

const VIDEO_QUALITY_ATTEMPTS: Array<{
  duration: string;
  durationSeconds: number;
  resolution: '4k' | '1080p' | '720p';
}> = [
  {duration: '10s', durationSeconds: 10, resolution: '4k'},
  {duration: '10s', durationSeconds: 10, resolution: '1080p'},
  {duration: '8s', durationSeconds: 8, resolution: '720p'},
];

async function startOmniVideoGenerationAtAttempt(
  ai: GoogleGenAI,
  prompt: string,
  imageBytes: string,
  mimeType: string,
  startIndex = 0,
): Promise<{
  interactionId: string;
  initialInteraction: InteractionVideoResult;
  durationSeconds: number;
  resolution: string;
  resolutionIndex: number;
}> {
  let lastError: unknown;
  for (let i = startIndex; i < VIDEO_QUALITY_ATTEMPTS.length; i++) {
    const attempt = VIDEO_QUALITY_ATTEMPTS[i];
    try {
      const interaction = (await ai.interactions.create(
        {
          model: VIDEO_MODEL,
          input: [
            {
              type: 'image',
              mime_type: mimeType,
              data: imageBytes,
            },
            {
              type: 'text',
              text: prompt,
            },
          ],
          background: true,
          store: true,
          stream: false,
          response_format: {
            type: 'video',
            aspect_ratio: '9:16',
            duration: attempt.duration,
            resolution: attempt.resolution,
          },
        },
        {timeout: 120000},
      )) as unknown as InteractionVideoResult;
      return {
        interactionId: interaction.id,
        initialInteraction: interaction,
        durationSeconds: attempt.durationSeconds,
        resolution: attempt.resolution,
        resolutionIndex: i,
      };
    } catch (err) {
      lastError = err;
      const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
      const isParamRejection =
        msg.includes('duration') ||
        msg.includes('resolution') ||
        msg.includes('invalid_argument') ||
        msg.includes('invalid argument') ||
        msg.includes('unsupported');
      if (!isParamRejection) {
        throw err;
      }
    }
  }
  throw lastError;
}

async function extractVideoBufferFromInteraction(
  interaction: InteractionVideoResult,
): Promise<Buffer> {
  const videoPart = interaction.output_video;
  if (videoPart?.data) {
    return Buffer.from(videoPart.data, 'base64');
  }
  if (videoPart?.uri) {
    if (!isAllowedGoogleVideoUri(videoPart.uri)) {
      throw new Error('Unexpected video download host returned by API.');
    }
    const apiKey = process.env.GEMINI_API_KEY ?? '';
    const dlRes = await fetch(videoPart.uri, {
      headers: {'x-goog-api-key': apiKey},
    });
    if (!dlRes.ok) {
      throw new Error(`Failed to retrieve generated video (${dlRes.status}).`);
    }
    return Buffer.from(await dlRes.arrayBuffer());
  }
  throw new Error('No video output was returned by the model. Please try a different portrait or prompt.');
}

async function generateTikTokCaption(
  effectLabel: string,
  promptText: string,
  backgroundChange: string,
  outfitChange: string,
): Promise<string> {
  try {
    const ai = getAiClient();
    const contextParts = [
      `Effect: ${effectLabel}`,
      promptText ? `User prompt: ${promptText}` : '',
      backgroundChange ? `Background: ${backgroundChange}` : '',
      outfitChange ? `Outfit: ${outfitChange}` : '',
    ]
      .filter(Boolean)
      .join(' | ');

    const response = await ai.models.generateContent({
      model: CAPTION_MODEL,
      contents: `Write one short viral TikTok caption (1 punchy hook line + 5 trending hashtags) for a 4K AI transformation video. Context: ${contextParts}. Keep it under 220 characters and return only the caption text with hashtags.`,
    });
    const text = response.text?.trim();
    if (text) return text;
  } catch {
    // Non-fatal fallback for caption generation
  }
  const cleanTag = effectLabel.replace(/[^a-zA-Z0-9]/g, '');
  return `Wait for the ${effectLabel} glow up! #EffectVibes #${cleanTag || 'AIVideo'} #4KTransform #ViralVideo #Trending`;
}

const app = express();
app.use(express.json({limit: '16mb'}));

app.post('/api/wallpapers/generate', async (req: Request, res: Response) => {
  try {
    const {
      imageBase64,
      mimeType,
      effectId,
      promptText,
      faceKeep = true,
      backgroundChange = '',
      outfitChange = '',
      ageMode = 'keep',
      glowUp = true,
      unlockToken = '',
    } = req.body ?? {};

    if (typeof mimeType !== 'string' || !ALLOWED_IMAGE_MIMES.has(mimeType)) {
      res.status(400).json({error: 'Please upload a valid JPG, PNG, or WebP photo.'});
      return;
    }

    if (typeof imageBase64 !== 'string' || imageBase64.trim().length < 32) {
      res.status(400).json({error: 'Please upload a portrait photo first.'});
      return;
    }

    const cleanBase64 = imageBase64.replace(/^data:image\/[a-z0-9.+-]+;base64,/i, '').trim();
    const decodedBytes = Buffer.from(cleanBase64, 'base64');
    if (decodedBytes.length === 0 || decodedBytes.length > MAX_IMAGE_BYTES) {
      res.status(400).json({error: 'Image size must be between 1 KB and 10 MB.'});
      return;
    }

    const safeEffectId = typeof effectId === 'string' ? effectId : 'custom';
    const safePromptText = typeof promptText === 'string' ? promptText.slice(0, 500) : '';

    if (safeEffectId === 'custom' && safePromptText.trim().length < 2) {
      res.status(400).json({error: 'Please choose an effect or type your 4K wallpaper idea.'});
      return;
    }

    const built = buildCinematicPrompt({
      effectId: safeEffectId,
      promptText: safePromptText,
      faceKeep: Boolean(faceKeep),
      voiceStyle: 'natural-sfx',
      backgroundChange: typeof backgroundChange === 'string' ? backgroundChange.slice(0, 140) : '',
      outfitChange: typeof outfitChange === 'string' ? outfitChange.slice(0, 140) : '',
      ageMode: typeof ageMode === 'string' ? ageMode : 'keep',
      glowUp: Boolean(glowUp),
      mode: 'wallpaper',
    });

    const authHeader = req.headers.authorization ?? '';
    const bearer = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
    const suppliedToken = bearer || (typeof unlockToken === 'string' ? unlockToken.trim() : '');
    let unlockedAtStart = false;
    let updatedPassInfo: {
      remainingCredits: number;
      unlimitedUntil: number | null;
      maxTier: EffectTier | 'all';
    } | null = null;

    if (suppliedToken) {
      const pass = passes.get(suppliedToken);
      if (pass && pass.maxTier === 'all' && consumePassForTier(pass, built.tier)) {
        unlockedAtStart = true;
        updatedPassInfo = {
          remainingCredits: pass.remainingCredits,
          unlimitedUntil: pass.unlimitedUntil,
          maxTier: pass.maxTier,
        };
      }
    }

    const ai = getAiClient();
    const sizeCandidates: Array<'4K' | '2K' | '1K'> = ['4K', '2K', '1K'];
    let responseImageData: string | null = null;
    let responseMime = 'image/png';
    let chosenResolution = '4K';
    let lastError: unknown;

    for (const imageSize of sizeCandidates) {
      try {
        const result = await ai.models.generateContent({
          model: WALLPAPER_MODEL,
          contents: {
            parts: [
              {
                inlineData: {
                  data: cleanBase64,
                  mimeType,
                },
              },
              {
                text: built.prompt,
              },
            ],
          },
          config: {
            imageConfig: {
              aspectRatio: '9:16',
              imageSize,
            },
          },
        });

        for (const part of result.candidates?.[0]?.content?.parts ?? []) {
          if (part.inlineData?.data) {
            responseImageData = part.inlineData.data;
            responseMime = part.inlineData.mimeType || 'image/png';
            chosenResolution = imageSize;
            break;
          }
        }
        if (responseImageData) break;
      } catch (err) {
        lastError = err;
        const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
        const isSizeReject =
          msg.includes('imagesize') ||
          msg.includes('invalid_argument') ||
          msg.includes('invalid argument') ||
          msg.includes('unsupported');
        if (!isSizeReject) {
          throw err;
        }
      }
    }

    if (!responseImageData) {
      if (lastError) throw lastError;
      res.status(500).json({
        error: 'No 4K wallpaper image was returned by the model. Please try another portrait or prompt.',
      });
      return;
    }

    const fileExt = responseMime.includes('jpeg') || responseMime.includes('jpg') ? 'jpg' : responseMime.includes('webp') ? 'webp' : 'png';
    const jobId = crypto.randomUUID();
    const filePath = resolveConfinedPath(`${jobId}.${fileExt}`);
    await fs.promises.writeFile(filePath, Buffer.from(responseImageData, 'base64'));

    const caption = await generateTikTokCaption(
      built.effectLabel,
      safePromptText,
      typeof backgroundChange === 'string' ? backgroundChange : '',
      typeof outfitChange === 'string' ? outfitChange : '',
    );

    const job: VideoJob = {
      jobId,
      kind: 'wallpaper',
      interactionId: '',
      effectId: built.effectId,
      effectLabel: built.effectLabel,
      tier: built.tier,
      priceGhs: built.priceGhs,
      safeEffectSlug: built.safeEffectSlug,
      status: 'completed',
      prompt: built.prompt,
      imageBytes: '',
      mimeType,
      fileExt,
      outputMimeType: responseMime,
      resolutionIndex: 0,
      filePath,
      caption,
      unlocked: unlockedAtStart,
      durationSeconds: 0,
      resolution: chosenResolution,
      createdAt: Date.now(),
    };

    await persistJobMeta(job);
    jobs.set(jobId, job);

    res.json({
      jobId,
      kind: 'wallpaper',
      status: 'completed',
      mediaUrl: `/api/wallpapers/file/${jobId}`,
      effectLabel: built.effectLabel,
      tier: built.tier,
      priceGhs: built.priceGhs,
      resolution: chosenResolution,
      durationSeconds: 0,
      unlocked: unlockedAtStart,
      caption,
      passUpdate: updatedPassInfo,
    });
  } catch (err) {
    const formatted = formatGeminiError(err);
    res.status(formatted.status).json({error: formatted.message});
  }
});

app.get('/api/wallpapers/file/:jobId', async (req: Request, res: Response) => {
  const jobId = String(req.params.jobId ?? '');
  if (!UUID_REGEX.test(jobId)) {
    res.status(400).json({error: 'Invalid wallpaper ID.'});
    return;
  }

  let job = jobs.get(jobId);
  if (!job) {
    job = (await loadJobFromDisk(jobId)) ?? undefined;
  }
  if (!job || job.status !== 'completed' || !job.filePath) {
    res.status(404).json({error: 'Wallpaper file not found or expired.'});
    return;
  }

  const isDownload = req.query.download === '1';
  if (isDownload && !job.unlocked) {
    res.status(402).json({
      error: `Pay ${job.priceGhs} GHS via Mobile Money (0595201015) to unlock Ultra 4K download & wallpaper setup.`,
    });
    return;
  }

  const safePath = resolveConfinedPath(`${jobId}.${job.fileExt}`);
  if (!fs.existsSync(safePath)) {
    res.status(404).json({error: 'Wallpaper file expired.'});
    return;
  }

  if (isDownload) {
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="EffectVibes-Wallpaper-${job.safeEffectSlug}-4K.${job.fileExt}"`,
    );
  }

  res.setHeader('Content-Type', job.outputMimeType || 'image/png');
  fs.createReadStream(safePath).pipe(res);
});

app.post('/api/videos/generate', async (req: Request, res: Response) => {
  try {
    const {
      imageBase64,
      mimeType,
      effectId,
      promptText,
      faceKeep = true,
      voiceStyle = 'trending-afrobeats',
      backgroundChange = '',
      outfitChange = '',
      ageMode = 'keep',
      glowUp = true,
      mode = 'video',
      unlockToken = '',
    } = req.body ?? {};

    if (typeof mimeType !== 'string' || !ALLOWED_IMAGE_MIMES.has(mimeType)) {
      res.status(400).json({error: 'Please upload a valid JPG, PNG, or WebP photo.'});
      return;
    }

    if (typeof imageBase64 !== 'string' || imageBase64.trim().length < 32) {
      res.status(400).json({error: 'Please upload a portrait photo first.'});
      return;
    }

    const cleanBase64 = imageBase64.replace(/^data:image\/[a-z0-9.+-]+;base64,/i, '').trim();
    const decodedBytes = Buffer.from(cleanBase64, 'base64');
    if (decodedBytes.length === 0 || decodedBytes.length > MAX_IMAGE_BYTES) {
      res.status(400).json({error: 'Image size must be between 1 KB and 10 MB.'});
      return;
    }

    const jobKind: JobKind = mode === 'live-wallpaper' ? 'live-wallpaper' : 'video';
    const safeEffectId = typeof effectId === 'string' ? effectId : 'custom';
    const safePromptText = typeof promptText === 'string' ? promptText.slice(0, 500) : '';

    if (safeEffectId === 'custom' && safePromptText.trim().length < 2) {
      res.status(400).json({error: 'Please choose an effect or type what you want to create.'});
      return;
    }

    const built = buildCinematicPrompt({
      effectId: safeEffectId,
      promptText: safePromptText,
      faceKeep: Boolean(faceKeep),
      voiceStyle: typeof voiceStyle === 'string' ? voiceStyle : 'trending-afrobeats',
      backgroundChange: typeof backgroundChange === 'string' ? backgroundChange.slice(0, 140) : '',
      outfitChange: typeof outfitChange === 'string' ? outfitChange.slice(0, 140) : '',
      ageMode: typeof ageMode === 'string' ? ageMode : 'keep',
      glowUp: Boolean(glowUp),
      mode: jobKind,
    });

    const authHeader = req.headers.authorization ?? '';
    const bearer = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
    const suppliedToken = bearer || (typeof unlockToken === 'string' ? unlockToken.trim() : '');
    let unlockedAtStart = false;
    let updatedPassInfo: {
      remainingCredits: number;
      unlimitedUntil: number | null;
      maxTier: EffectTier | 'all';
    } | null = null;

    if (suppliedToken) {
      const pass = passes.get(suppliedToken);
      if (pass && consumePassForTier(pass, built.tier)) {
        unlockedAtStart = true;
        updatedPassInfo = {
          remainingCredits: pass.remainingCredits,
          unlimitedUntil: pass.unlimitedUntil,
          maxTier: pass.maxTier,
        };
      }
    }

    const ai = getAiClient();
    const {interactionId, initialInteraction, durationSeconds, resolution, resolutionIndex} =
      await startOmniVideoGenerationAtAttempt(ai, built.prompt, cleanBase64, mimeType, 0);

    const jobId = crypto.randomUUID();
    const captionPromise = generateTikTokCaption(
      built.effectLabel,
      safePromptText,
      typeof backgroundChange === 'string' ? backgroundChange : '',
      typeof outfitChange === 'string' ? outfitChange : '',
    );

    const job: VideoJob = {
      jobId,
      kind: jobKind,
      interactionId,
      effectId: built.effectId,
      effectLabel: built.effectLabel,
      tier: built.tier,
      priceGhs: built.priceGhs,
      safeEffectSlug: built.safeEffectSlug,
      status: 'processing',
      prompt: built.prompt,
      imageBytes: cleanBase64,
      mimeType,
      fileExt: 'mp4',
      outputMimeType: 'video/mp4',
      resolutionIndex,
      unlocked: unlockedAtStart,
      durationSeconds,
      resolution,
      createdAt: Date.now(),
    };

    if (initialInteraction.status === 'completed') {
      const videoBuffer = await extractVideoBufferFromInteraction(initialInteraction);
      const filePath = resolveConfinedPath(`${jobId}.mp4`);
      await fs.promises.writeFile(filePath, videoBuffer);
      job.filePath = filePath;
      job.status = 'completed';
      job.caption = await captionPromise;
      await persistJobMeta(job);
    } else {
      captionPromise.then((cap) => {
        const existing = jobs.get(jobId);
        if (existing) existing.caption = cap;
      });
    }

    jobs.set(jobId, job);

    res.json({
      jobId,
      kind: jobKind,
      status: job.status,
      videoUrl: job.status === 'completed' ? `/api/videos/file/${jobId}` : undefined,
      effectLabel: built.effectLabel,
      tier: built.tier,
      priceGhs: built.priceGhs,
      durationSeconds,
      resolution,
      unlocked: unlockedAtStart,
      caption: job.caption ?? '',
      passUpdate: updatedPassInfo,
    });
  } catch (err) {
    const formatted = formatGeminiError(err);
    res.status(formatted.status).json({error: formatted.message});
  }
});

async function handleJobStatus(req: Request, res: Response) {
  const jobId = String(req.params.jobId ?? '');
  if (!UUID_REGEX.test(jobId)) {
    res.status(400).json({error: 'Invalid job ID.'});
    return;
  }

  let job = jobs.get(jobId);
  if (!job) {
    job = (await loadJobFromDisk(jobId)) ?? undefined;
  }
  if (!job) {
    res.status(404).json({error: 'Item not found.'});
    return;
  }

  const fileUrl =
    job.kind === 'wallpaper' ? `/api/wallpapers/file/${jobId}` : `/api/videos/file/${jobId}`;

  if (job.status === 'completed') {
    res.json({
      jobId,
      kind: job.kind,
      status: 'completed',
      mediaUrl: fileUrl,
      videoUrl: fileUrl,
      effectLabel: job.effectLabel,
      tier: job.tier,
      priceGhs: job.priceGhs,
      durationSeconds: job.durationSeconds,
      resolution: job.resolution,
      unlocked: job.unlocked,
      caption: job.caption ?? '',
    });
    return;
  }

  if (job.status === 'failed') {
    res.json({jobId, status: 'failed', error: job.error || 'Video generation failed.'});
    return;
  }

  try {
    const ai = getAiClient();
    const interaction = (await ai.interactions.get(job.interactionId, {
      stream: false,
    })) as unknown as InteractionVideoResult;

    if (interaction.status === 'in_progress' || interaction.status === 'queued') {
      res.json({
        jobId,
        status: 'processing',
        effectLabel: job.effectLabel,
        tier: job.tier,
        priceGhs: job.priceGhs,
        durationSeconds: job.durationSeconds,
        resolution: job.resolution,
      });
      return;
    }

    if (interaction.status !== 'completed') {
      const errorDetail = interaction.errors
        ?.map((e) => [e.code, e.message].filter(Boolean).join(': '))
        .filter(Boolean)
        .join(' | ');
      console.error('Omni video interaction failed:', interaction.status, interaction.errors);

      // Automatically fall back across resolutions/durations if higher tier fails
      if (job.resolutionIndex + 1 < VIDEO_QUALITY_ATTEMPTS.length && job.imageBytes) {
        const nextAttempt = await startOmniVideoGenerationAtAttempt(
          ai,
          job.prompt,
          job.imageBytes,
          job.mimeType,
          job.resolutionIndex + 1,
        );
        job.interactionId = nextAttempt.interactionId;
        job.resolutionIndex = nextAttempt.resolutionIndex;
        job.resolution = nextAttempt.resolution;
        job.durationSeconds = nextAttempt.durationSeconds;
        res.json({
          jobId,
          status: 'processing',
          effectLabel: job.effectLabel,
          tier: job.tier,
          priceGhs: job.priceGhs,
          durationSeconds: job.durationSeconds,
          resolution: job.resolution,
        });
        return;
      }

      const isQuota =
        (errorDetail ?? '').toLowerCase().includes('resource_exhausted') ||
        (errorDetail ?? '').toLowerCase().includes('quota') ||
        interaction.status === 'budget_exceeded';

      job.status = 'failed';
      job.error = isQuota
        ? 'Your Google AI Studio API key does not have paid quota for AI video generation yet. Select a billing-enabled API key in Settings > Secrets and try again.'
        : errorDetail || `Video generation ended with status: ${interaction.status}`;
      res.json({jobId, status: 'failed', error: job.error});
      return;
    }

    const videoBuffer = await extractVideoBufferFromInteraction(interaction);
    const filePath = resolveConfinedPath(`${jobId}.mp4`);
    await fs.promises.writeFile(filePath, videoBuffer);
    job.filePath = filePath;
    job.status = 'completed';

    if (!job.caption) {
      job.caption = await generateTikTokCaption(job.effectLabel, '', '', '');
    }
    await persistJobMeta(job);

    res.json({
      jobId,
      kind: job.kind,
      status: 'completed',
      mediaUrl: `/api/videos/file/${jobId}`,
      videoUrl: `/api/videos/file/${jobId}`,
      effectLabel: job.effectLabel,
      tier: job.tier,
      priceGhs: job.priceGhs,
      durationSeconds: job.durationSeconds,
      resolution: job.resolution,
      unlocked: job.unlocked,
      caption: job.caption,
    });
  } catch (err) {
    const formatted = formatGeminiError(err);
    job.status = 'failed';
    job.error = formatted.message;
    res.status(formatted.status).json({error: formatted.message});
  }
}

app.get('/api/videos/status/:jobId', handleJobStatus);
app.get('/api/jobs/status/:jobId', handleJobStatus);

app.get('/api/videos/file/:jobId', async (req: Request, res: Response) => {
  const jobId = String(req.params.jobId ?? '');
  if (!UUID_REGEX.test(jobId)) {
    res.status(400).json({error: 'Invalid video ID.'});
    return;
  }

  let job = jobs.get(jobId);
  if (!job) {
    job = (await loadJobFromDisk(jobId)) ?? undefined;
  }
  if (!job || job.status !== 'completed' || !job.filePath) {
    res.status(404).json({error: 'Video file not ready or expired.'});
    return;
  }

  const isDownload = req.query.download === '1';
  if (isDownload && !job.unlocked) {
    res.status(402).json({
      error: `Pay ${job.priceGhs} GHS via Mobile Money (0595201015) to unlock watermark-free download.`,
    });
    return;
  }

  const safePath = resolveConfinedPath(`${jobId}.mp4`);
  if (!fs.existsSync(safePath)) {
    res.status(404).json({error: 'Video file expired.'});
    return;
  }

  const stat = await fs.promises.stat(safePath);
  const fileSize = stat.size;

  if (isDownload) {
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="EffectVibes-${job.safeEffectSlug}-4K.mp4"`,
    );
  }

  const rangeHeader = req.headers.range;
  if (rangeHeader) {
    const parts = rangeHeader.replace(/bytes=/, '').split('-');
    const start = Number.parseInt(parts[0], 10);
    const end = parts[1] ? Number.parseInt(parts[1], 10) : fileSize - 1;
    if (Number.isNaN(start) || Number.isNaN(end) || start > end || end >= fileSize) {
      res.status(416).setHeader('Content-Range', `bytes */${fileSize}`).end();
      return;
    }
    const chunkSize = end - start + 1;
    res.writeHead(206, {
      'Content-Range': `bytes ${start}-${end}/${fileSize}`,
      'Accept-Ranges': 'bytes',
      'Content-Length': chunkSize,
      'Content-Type': 'video/mp4',
    });
    fs.createReadStream(safePath, {start, end}).pipe(res);
    return;
  }

  res.writeHead(200, {
    'Content-Length': fileSize,
    'Content-Type': 'video/mp4',
    'Accept-Ranges': 'bytes',
  });
  fs.createReadStream(safePath).pipe(res);
});

app.post('/api/captions/generate', async (req: Request, res: Response) => {
  const {effectLabel, promptText, backgroundChange, outfitChange} = req.body ?? {};
  const label = typeof effectLabel === 'string' && effectLabel.trim() ? effectLabel.trim() : 'EffectVibes';
  const caption = await generateTikTokCaption(
    label,
    typeof promptText === 'string' ? promptText : '',
    typeof backgroundChange === 'string' ? backgroundChange : '',
    typeof outfitChange === 'string' ? outfitChange : '',
  );
  res.json({caption});
});

app.get('/api/payments/config', (_req: Request, res: Response) => {
  const publicKey = (
    process.env.PAYSTACK_PUBLIC_KEY ||
    process.env.VITE_PAYSTACK_PUBLIC_KEY ||
    ''
  ).trim();
  const secretConfigured = Boolean(process.env.PAYSTACK_SECRET_KEY?.trim());
  res.json({
    paystackPublicKey: publicKey || null,
    paystackEnabled: Boolean(publicKey && secretConfigured),
    paystackSecretConfigured: secretConfigured,
  });
});

app.post('/api/payments/paystack/verify', async (req: Request, res: Response) => {
  const {reference, jobId, planId, customerName, whatsappNumber, email} = req.body ?? {};

  const secretKey = process.env.PAYSTACK_SECRET_KEY?.trim();
  if (!secretKey) {
    res.status(503).json({
      error: 'Paystack server verification requires PAYSTACK_SECRET_KEY in Settings > Secrets.',
    });
    return;
  }

  const plan = PRICING_PLANS.find((p) => p.id === planId);
  if (!plan) {
    res.status(400).json({error: 'Please select a valid payment tier.'});
    return;
  }

  const cleanRef = typeof reference === 'string' ? reference.trim() : '';
  if (!/^[a-zA-Z0-9._-]{6,80}$/.test(cleanRef)) {
    res.status(400).json({error: 'Invalid Paystack transaction reference.'});
    return;
  }

  const cleanName = typeof customerName === 'string' ? customerName.trim() : 'EffectVibes User';
  const cleanWhatsapp = typeof whatsappNumber === 'string' ? whatsappNumber.trim() : '';
  const txKey = `PAYSTACK:${cleanRef.toUpperCase()}`;

  const existingToken = usedTransactions.get(txKey);
  if (existingToken) {
    const existingPass = passes.get(existingToken);
    if (existingPass) {
      if (typeof jobId === 'string' && UUID_REGEX.test(jobId)) {
        const job = jobs.get(jobId) ?? (await loadJobFromDisk(jobId));
        if (job && !job.unlocked) {
          if (!canPassUnlockTier(existingPass, job.tier)) {
            res.status(402).json({
              error: `This effect requires ${job.priceGhs} GHS (${job.tier} tier) or Weekly Unlimited.`,
            });
            return;
          }
          if (consumePassForTier(existingPass, job.tier)) {
            job.unlocked = true;
            await persistJobMeta(job).catch(() => {});
          }
        }
      }
      res.json({
        unlocked: true,
        unlockToken: existingPass.token,
        planId: existingPass.planId,
        maxTier: existingPass.maxTier,
        remainingCredits: existingPass.remainingCredits,
        unlimitedUntil: existingPass.unlimitedUntil,
      });
      return;
    }
  }

  try {
    const verifyRes = await fetch(
      `https://api.paystack.co/transaction/verify/${encodeURIComponent(cleanRef)}`,
      {
        headers: {
          Authorization: `Bearer ${secretKey}`,
        },
      },
    );
    const verifyData = (await verifyRes.json()) as {
      status?: boolean;
      message?: string;
      data?: {
        status?: string;
        amount?: number;
        currency?: string;
        customer?: {email?: string};
      };
    };

    if (!verifyRes.ok || !verifyData.status || verifyData.data?.status !== 'success') {
      res.status(402).json({
        error: verifyData.message || 'Paystack payment could not be confirmed as successful.',
      });
      return;
    }

    const currency = String(verifyData.data?.currency ?? '').toUpperCase();
    const paidPesewas = Number(verifyData.data?.amount ?? 0);
    const requiredPesewas = plan.priceGhs * 100;

    if (currency !== 'GHS' || !Number.isFinite(paidPesewas) || paidPesewas < requiredPesewas) {
      res.status(402).json({
        error: `Paystack amount mismatch: expected at least ${plan.priceGhs} GHS.`,
      });
      return;
    }

    const token = crypto.randomBytes(24).toString('hex');
    const unlimitedUntil =
      plan.credits === -1 ? Date.now() + 7 * 24 * 60 * 60 * 1000 : null;

    const pass: UnlockPass = {
      token,
      planId: plan.id,
      maxTier: plan.maxTier,
      remainingCredits: plan.credits,
      unlimitedUntil,
      transactionId: txKey,
      customerName: cleanName || (typeof email === 'string' ? email.slice(0, 60) : 'Paystack User'),
      whatsappNumber: cleanWhatsapp || 'paystack',
      createdAt: Date.now(),
    };

    let unlockedJob = false;
    if (typeof jobId === 'string' && UUID_REGEX.test(jobId)) {
      const job = jobs.get(jobId) ?? (await loadJobFromDisk(jobId));
      if (job && !job.unlocked) {
        if (!canPassUnlockTier(pass, job.tier)) {
          res.status(402).json({
            error: `Selected item requires ${job.priceGhs} GHS or Weekly Unlimited (50 GHS).`,
          });
          return;
        }
        if (consumePassForTier(pass, job.tier)) {
          job.unlocked = true;
          unlockedJob = true;
          await persistJobMeta(job).catch(() => {});
        }
      }
    }

    passes.set(token, pass);
    usedTransactions.set(txKey, token);
    await persistPassesToDisk();

    res.json({
      unlocked: unlockedJob || pass.remainingCredits !== 0,
      unlockToken: token,
      planId: pass.planId,
      maxTier: pass.maxTier,
      remainingCredits: pass.remainingCredits,
      unlimitedUntil: pass.unlimitedUntil,
    });
  } catch {
    res.status(502).json({error: 'Unable to reach Paystack verification service. Please try again.'});
  }
});

app.post('/api/payments/verify', async (req: Request, res: Response) => {
  const {jobId, planId, transactionId, customerName, whatsappNumber} = req.body ?? {};

  const plan = PRICING_PLANS.find((p) => p.id === planId);
  if (!plan) {
    res.status(400).json({error: 'Please select a valid Mobile Money tier.'});
    return;
  }

  const cleanTx = typeof transactionId === 'string' ? transactionId.trim() : '';
  if (!/^[a-zA-Z0-9._-]{6,40}$/.test(cleanTx)) {
    res.status(400).json({
      error: 'Enter a valid Mobile Money Transaction ID (at least 6 letters or digits).',
    });
    return;
  }

  const cleanName = typeof customerName === 'string' ? customerName.trim() : '';
  if (cleanName.length < 2 || cleanName.length > 80) {
    res.status(400).json({error: 'Please enter your full name.'});
    return;
  }

  const cleanWhatsapp = typeof whatsappNumber === 'string' ? whatsappNumber.trim() : '';
  const digitsOnly = cleanWhatsapp.replace(/\D/g, '');
  if (digitsOnly.length < 9 || digitsOnly.length > 15) {
    res.status(400).json({error: 'Please enter a valid WhatsApp number (e.g. 0595201015).'});
    return;
  }

  const txKey = cleanTx.toUpperCase();
  const existingToken = usedTransactions.get(txKey);
  if (existingToken) {
    const existingPass = passes.get(existingToken);
    if (existingPass) {
      if (typeof jobId === 'string' && UUID_REGEX.test(jobId)) {
        const job = jobs.get(jobId) ?? (await loadJobFromDisk(jobId));
        if (job && !job.unlocked) {
          if (!canPassUnlockTier(existingPass, job.tier)) {
            res.status(402).json({
              error: `This effect is ${job.tier.toUpperCase()} (${job.priceGhs} GHS). Please choose the matching plan or Weekly Unlimited.`,
            });
            return;
          }
          if (consumePassForTier(existingPass, job.tier)) {
            job.unlocked = true;
            await persistJobMeta(job).catch(() => {});
          }
        }
      }
      res.json({
        unlocked: true,
        unlockToken: existingPass.token,
        planId: existingPass.planId,
        maxTier: existingPass.maxTier,
        remainingCredits: existingPass.remainingCredits,
        unlimitedUntil: existingPass.unlimitedUntil,
      });
      return;
    }
  }

  const token = crypto.randomBytes(24).toString('hex');
  const unlimitedUntil =
    plan.credits === -1 ? Date.now() + 7 * 24 * 60 * 60 * 1000 : null;

  const pass: UnlockPass = {
    token,
    planId: plan.id,
    maxTier: plan.maxTier,
    remainingCredits: plan.credits,
    unlimitedUntil,
    transactionId: txKey,
    customerName: cleanName,
    whatsappNumber: cleanWhatsapp,
    createdAt: Date.now(),
  };

  let unlockedJob = false;
  if (typeof jobId === 'string' && UUID_REGEX.test(jobId)) {
    const job = jobs.get(jobId) ?? (await loadJobFromDisk(jobId));
    if (job && !job.unlocked) {
      if (!canPassUnlockTier(pass, job.tier)) {
        res.status(402).json({
          error: `Selected effect requires ${job.priceGhs} GHS (${job.tier} tier) or Weekly Unlimited (50 GHS).`,
        });
        return;
      }
      if (consumePassForTier(pass, job.tier)) {
        job.unlocked = true;
        unlockedJob = true;
        await persistJobMeta(job).catch(() => {});
      }
    }
  }

  passes.set(token, pass);
  usedTransactions.set(txKey, token);
  await persistPassesToDisk();

  res.json({
    unlocked: unlockedJob || pass.remainingCredits !== 0,
    unlockToken: token,
    planId: pass.planId,
    maxTier: pass.maxTier,
    remainingCredits: pass.remainingCredits,
    unlimitedUntil: pass.unlimitedUntil,
  });
});

async function handleUnlockJob(req: Request, res: Response) {
  const jobId = String(req.params.jobId ?? '');
  if (!UUID_REGEX.test(jobId)) {
    res.status(400).json({error: 'Invalid media ID.'});
    return;
  }

  const job = jobs.get(jobId) ?? (await loadJobFromDisk(jobId));
  if (!job) {
    res.status(404).json({error: 'Generated item not found.'});
    return;
  }

  if (job.unlocked) {
    res.json({unlocked: true});
    return;
  }

  const authHeader = req.headers.authorization ?? '';
  const bearerToken = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  const bodyToken = typeof req.body?.unlockToken === 'string' ? req.body.unlockToken.trim() : '';
  const token = bearerToken || bodyToken;

  const pass = passes.get(token);
  if (!pass) {
    res.status(401).json({error: 'No active Mobile Money pass found. Please pay via MoMo 0595201015.'});
    return;
  }

  if (!canPassUnlockTier(pass, job.tier)) {
    res.status(402).json({
      error: `This ${job.effectLabel} requires ${job.priceGhs} GHS or Weekly Unlimited (50 GHS).`,
    });
    return;
  }

  consumePassForTier(pass, job.tier);
  job.unlocked = true;
  await persistJobMeta(job).catch(() => {});

  res.json({
    unlocked: true,
    maxTier: pass.maxTier,
    remainingCredits: pass.remainingCredits,
    unlimitedUntil: pass.unlimitedUntil,
  });
}

app.post('/api/videos/:jobId/unlock', handleUnlockJob);
app.post('/api/jobs/:jobId/unlock', handleUnlockJob);

app.post('/api/passes/unlock-preset', (req: Request, res: Response) => {
  const authHeader = req.headers.authorization ?? '';
  const bearerToken = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  const bodyToken = typeof req.body?.unlockToken === 'string' ? req.body.unlockToken.trim() : '';
  const token = bearerToken || bodyToken;
  const requiredTier: EffectTier =
    req.body?.tier === 'normal' || req.body?.tier === 'rare' || req.body?.tier === 'ultra'
      ? req.body.tier
      : 'ultra';

  const pass = passes.get(token);
  if (!pass) {
    res.status(401).json({error: 'No active Mobile Money pass found. Please pay via MoMo 0595201015.'});
    return;
  }

  if (!canPassUnlockTier(pass, requiredTier)) {
    res.status(402).json({
      error: 'This Ultra Rare Live Wallpaper requires 20 GHS or Weekly Unlimited (50 GHS).',
    });
    return;
  }

  consumePassForTier(pass, requiredTier);
  res.json({
    unlocked: true,
    maxTier: pass.maxTier,
    remainingCredits: pass.remainingCredits,
    unlimitedUntil: pass.unlimitedUntil,
  });
});

async function startServer() {
  const httpServer = http.createServer(app);

  if (process.env.NODE_ENV !== 'production') {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        ws: {server: httpServer},
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.resolve(distDir, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`EffectVibes server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
