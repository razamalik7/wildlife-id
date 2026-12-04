-- Phase 2: Rustle Campfire Social & Loose ID Verification
-- Target project: aniML (tfbmczhkgyfdrvvzeupz)

-- 1. Extend public.observations with visibility, note, and park_id
ALTER TABLE public.observations
  ADD COLUMN IF NOT EXISTS note text,
  ADD COLUMN IF NOT EXISTS visibility text NOT NULL DEFAULT 'public',
  ADD COLUMN IF NOT EXISTS park_id integer;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint WHERE conname = 'observations_visibility_check'
  ) THEN
    ALTER TABLE public.observations
      ADD CONSTRAINT observations_visibility_check
      CHECK (visibility IN ('public', 'friends', 'private'));
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_observations_species_vis
  ON public.observations (species, visibility, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_observations_user_id
  ON public.observations (user_id);
CREATE INDEX IF NOT EXISTS idx_observations_park_id
  ON public.observations (park_id) WHERE park_id IS NOT NULL;

-- 2. Ranger profiles table
CREATE TABLE IF NOT EXISTS public.profiles (
  id uuid PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
  username text UNIQUE,
  display_name text,
  avatar_pika text NOT NULL DEFAULT 'pika-face-friendly.png',
  pinned_patches text[] NOT NULL DEFAULT '{}',
  is_admin boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Public profiles are readable" ON public.profiles;
CREATE POLICY "Public profiles are readable"
  ON public.profiles FOR SELECT
  USING (true);

DROP POLICY IF EXISTS "Users can insert own profile" ON public.profiles;
CREATE POLICY "Users can insert own profile"
  ON public.profiles FOR INSERT
  WITH CHECK ((SELECT auth.uid()) = id AND is_admin = false);

DROP POLICY IF EXISTS "Users can update own profile" ON public.profiles;
CREATE POLICY "Users can update own profile"
  ON public.profiles FOR UPDATE
  USING ((SELECT auth.uid()) = id)
  WITH CHECK (
    (SELECT auth.uid()) = id
    AND is_admin = COALESCE(
      (SELECT p.is_admin FROM public.profiles p WHERE p.id = (SELECT auth.uid())),
      false
    )
  );

-- 3. Bilateral friendships table
CREATE TABLE IF NOT EXISTS public.friendships (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  requester_id uuid NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
  addressee_id uuid NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
  status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'accepted')),
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (requester_id, addressee_id),
  CHECK (requester_id <> addressee_id)
);

CREATE INDEX IF NOT EXISTS idx_friendships_requester ON public.friendships (requester_id, status);
CREATE INDEX IF NOT EXISTS idx_friendships_addressee ON public.friendships (addressee_id, status);

ALTER TABLE public.friendships ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Users see own friendships" ON public.friendships;
CREATE POLICY "Users see own friendships"
  ON public.friendships FOR SELECT
  USING ((SELECT auth.uid()) IN (requester_id, addressee_id));

DROP POLICY IF EXISTS "Users can send friend requests" ON public.friendships;
CREATE POLICY "Users can send friend requests"
  ON public.friendships FOR INSERT
  WITH CHECK ((SELECT auth.uid()) = requester_id AND status = 'pending');

DROP POLICY IF EXISTS "Addressees can respond to friend requests" ON public.friendships;
CREATE POLICY "Addressees can respond to friend requests"
  ON public.friendships FOR UPDATE
  USING ((SELECT auth.uid()) = addressee_id)
  WITH CHECK ((SELECT auth.uid()) = addressee_id);

DROP POLICY IF EXISTS "Users can remove own friendships" ON public.friendships;
CREATE POLICY "Users can remove own friendships"
  ON public.friendships FOR DELETE
  USING ((SELECT auth.uid()) IN (requester_id, addressee_id));

-- Additional RLS policies on observations (owner update, public read, accepted friends read)
DROP POLICY IF EXISTS "Users can update own observations" ON public.observations;
CREATE POLICY "Users can update own observations"
  ON public.observations FOR UPDATE
  USING ((SELECT auth.uid()) = user_id)
  WITH CHECK ((SELECT auth.uid()) = user_id);

DROP POLICY IF EXISTS "Public observations are readable" ON public.observations;
CREATE POLICY "Public observations are readable"
  ON public.observations FOR SELECT
  USING (visibility = 'public');

DROP POLICY IF EXISTS "Friends can view friends observations" ON public.observations;
CREATE POLICY "Friends can view friends observations"
  ON public.observations FOR SELECT
  USING (
    visibility = 'friends'
    AND EXISTS (
      SELECT 1 FROM public.friendships f
      WHERE f.status = 'accepted'
        AND (
          (f.requester_id = (SELECT auth.uid()) AND f.addressee_id = observations.user_id)
          OR (f.addressee_id = (SELECT auth.uid()) AND f.requester_id = observations.user_id)
        )
    )
  );

-- 4. Loose ID confirms table
CREATE TABLE IF NOT EXISTS public.observation_confirms (
  observation_id uuid NOT NULL REFERENCES public.observations(id) ON DELETE CASCADE,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (observation_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_observation_confirms_user ON public.observation_confirms (user_id);

ALTER TABLE public.observation_confirms ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Public can read confirms" ON public.observation_confirms;
CREATE POLICY "Public can read confirms"
  ON public.observation_confirms FOR SELECT
  USING (true);

DROP POLICY IF EXISTS "Users can confirm observations" ON public.observation_confirms;
CREATE POLICY "Users can confirm observations"
  ON public.observation_confirms FOR INSERT
  WITH CHECK ((SELECT auth.uid()) = user_id);

DROP POLICY IF EXISTS "Users can unconfirm observations" ON public.observation_confirms;
CREATE POLICY "Users can unconfirm observations"
  ON public.observation_confirms FOR DELETE
  USING ((SELECT auth.uid()) = user_id);

-- 5. Preset ink-stamp reactions table
CREATE TABLE IF NOT EXISTS public.observation_reactions (
  observation_id uuid NOT NULL REFERENCES public.observations(id) ON DELETE CASCADE,
  user_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  stamp_type text NOT NULL CHECK (stamp_type IN ('great_shot', 'rare_find', 'bucket_list')),
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (observation_id, user_id, stamp_type)
);

CREATE INDEX IF NOT EXISTS idx_observation_reactions_user ON public.observation_reactions (user_id);

ALTER TABLE public.observation_reactions ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Public can read reactions" ON public.observation_reactions;
CREATE POLICY "Public can read reactions"
  ON public.observation_reactions FOR SELECT
  USING (true);

DROP POLICY IF EXISTS "Users can react to observations" ON public.observation_reactions;
CREATE POLICY "Users can react to observations"
  ON public.observation_reactions FOR INSERT
  WITH CHECK ((SELECT auth.uid()) = user_id);

DROP POLICY IF EXISTS "Users can remove reactions" ON public.observation_reactions;
CREATE POLICY "Users can remove reactions"
  ON public.observation_reactions FOR DELETE
  USING ((SELECT auth.uid()) = user_id);

-- 6. Private ID challenges queue (tucked under three-dots menu)
CREATE TABLE IF NOT EXISTS public.id_challenges (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  observation_id uuid NOT NULL REFERENCES public.observations(id) ON DELETE CASCADE,
  reporter_id uuid NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  suggested_species text NOT NULL,
  note text,
  status text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'accepted', 'dismissed')),
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_id_challenges_obs ON public.id_challenges (observation_id);
CREATE INDEX IF NOT EXISTS idx_id_challenges_reporter ON public.id_challenges (reporter_id);
CREATE INDEX IF NOT EXISTS idx_id_challenges_status ON public.id_challenges (status, created_at DESC);

ALTER TABLE public.id_challenges ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Users can submit id challenges" ON public.id_challenges;
CREATE POLICY "Users can submit id challenges"
  ON public.id_challenges FOR INSERT
  WITH CHECK ((SELECT auth.uid()) = reporter_id);

DROP POLICY IF EXISTS "Reporters and admins can view id challenges" ON public.id_challenges;
CREATE POLICY "Reporters and admins can view id challenges"
  ON public.id_challenges FOR SELECT
  USING (
    (SELECT auth.uid()) = reporter_id
    OR EXISTS (
      SELECT 1 FROM public.profiles p
      WHERE p.id = (SELECT auth.uid()) AND p.is_admin = true
    )
  );

DROP POLICY IF EXISTS "Admins can update id challenges" ON public.id_challenges;
CREATE POLICY "Admins can update id challenges"
  ON public.id_challenges FOR UPDATE
  USING (
    EXISTS (
      SELECT 1 FROM public.profiles p
      WHERE p.id = (SELECT auth.uid()) AND p.is_admin = true
    )
  )
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM public.profiles p
      WHERE p.id = (SELECT auth.uid()) AND p.is_admin = true
    )
  );
