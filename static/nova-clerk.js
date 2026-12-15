(async function () {
  const publishableKey = window.NOVA_CLERK_PUBLISHABLE_KEY;
  const signInNode = document.getElementById('clerk-signin');
  const configError = document.getElementById('clerk-config-error');

  if (!publishableKey) {
    if (configError) configError.textContent = 'Clerk is not configured yet. Add CLERK_PUBLISHABLE_KEY to the server environment.';
    window.resolveNovaClerk(null);
    return;
  }

  function loadScript(src, attributes = {}) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = src;
      script.crossOrigin = 'anonymous';
      Object.entries(attributes).forEach(([key, value]) => script.setAttribute(key, value));
      script.onload = resolve;
      script.onerror = () => reject(new Error('Could not load the Clerk sign-in library.'));
      document.head.appendChild(script);
    });
  }

  try {
    const encodedHost = publishableKey.split('_')[2];
    if (!encodedHost) throw new Error('The Clerk publishable key is invalid.');
    const frontendApi = atob(encodedHost.replace(/-/g, '+').replace(/_/g, '/')).replace(/\$$/, '');
    const origin = `https://${frontendApi}`;

    await loadScript(`${origin}/npm/@clerk/ui@1/dist/ui.browser.js`);
    await loadScript(`${origin}/npm/@clerk/clerk-js@6/dist/clerk.browser.js`, {
      'data-clerk-publishable-key': publishableKey,
    });

    const clerk = window.Clerk;
    await clerk.load({ ui: { ClerkUI: window.__internal_ClerkUICtor } });
    window.NovaClerk = clerk;
    if (signInNode) {
      if (clerk.isSignedIn) {
        window.location.replace('/home');
      } else {
        clerk.mountSignIn(signInNode, {
          fallbackRedirectUrl: '/home',
          signUpFallbackRedirectUrl: '/home',
          signUpUrl: '/login',
          withSignUp: true,
        });
      }
    } else if (document.body.dataset.requiresAuth === 'true' && !clerk.isSignedIn) {
      window.location.replace('/login');
    }

    const name = clerk.user?.fullName || clerk.user?.username || 'Nova user';
    const email = clerk.user?.primaryEmailAddress?.emailAddress || '';
    const userNameNode = document.getElementById('navUsername');
    const displayNameNode = document.getElementById('displayName');
    const displayEmailNode = document.getElementById('displayEmail');
    const avatarNode = document.getElementById('userAvatarLetter');
    const greetingNode = document.getElementById('userGreeting');
    if (userNameNode) userNameNode.textContent = name;
    if (displayNameNode) displayNameNode.textContent = name;
    if (displayEmailNode) displayEmailNode.textContent = email;
    if (avatarNode) avatarNode.textContent = name.slice(0, 1).toUpperCase();
    if (greetingNode) greetingNode.textContent = `Welcome back, ${name}!`;

    const userButtonNode = document.getElementById('clerk-user-button');
    if (userButtonNode && clerk.isSignedIn) clerk.mountUserButton(userButtonNode);
    const logoutButton = document.getElementById('clerk-logout');
    if (logoutButton) logoutButton.addEventListener('click', () => clerk.signOut({ redirectUrl: '/login' }));

    if (document.body.dataset.logout === 'true') {
      if (clerk.isSignedIn) await clerk.signOut({ redirectUrl: '/login' });
      else window.location.replace('/login');
    }

    window.resolveNovaClerk(clerk);
  } catch (error) {
    if (configError) configError.textContent = error.message || 'Clerk could not be initialized.';
    console.error(error);
    window.resolveNovaClerk(null);
  }
})();
