import streamlit as st
import re

from database import register_user, login_user


def show_auth_page():

    st.markdown("""
    <style>

    /* DARK BACKGROUND */

    .stApp {
        background:
            radial-gradient(circle at 15% 20%, rgba(0,255,153,0.13), transparent 35%),
            radial-gradient(circle at 85% 75%, rgba(0,150,255,0.13), transparent 35%),
            #030605;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    /* FLOATING LEAVES */

    .leaf {
        position: fixed;
        z-index: 0;
        pointer-events: none;
        opacity: 0.4;
        font-size: 38px;
        filter: drop-shadow(0 0 12px #00ff99);
        animation: floatLeaf 7s ease-in-out infinite;
    }

    .leaf1 { top: 18%; left: 5%; }
    .leaf2 { top: 65%; left: 12%; animation-delay: 2s; }
    .leaf3 { top: 25%; right: 7%; animation-delay: 1s; }
    .leaf4 { top: 75%; right: 10%; animation-delay: 3s; }

    @keyframes floatLeaf {
        0%, 100% {
            transform: translateY(0) rotate(-10deg);
        }
        50% {
            transform: translateY(-30px) rotate(15deg);
        }
    }

    /* ANIMATED HEADING */

    .auth-title {
        text-align: center;
        font-size: clamp(35px, 6vw, 58px);
        font-weight: 900;
        letter-spacing: 4px;

        background: linear-gradient(
            90deg,
            #00ff99,
            #00d9ff,
            #a855f7,
            #00ff99
        );

        background-size: 300% auto;
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;

        animation: gradientMove 5s linear infinite;

        filter: drop-shadow(0 0 15px rgba(0,255,153,0.3));
        margin-top: 15px;
    }

    @keyframes gradientMove {
        to {
            background-position: 300% center;
        }
    }

    .auth-subtitle {
        text-align: center;
        color: #a0e8c8;
        font-size: 14px;
        letter-spacing: 5px;
    }

    .auth-tagline {
        text-align: center;
        color: #8ca99b;
        font-size: 14px;
        margin-bottom: 30px;
    }

    /* LOGIN CARD */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(
            145deg,
            rgba(15,32,25,0.96),
            rgba(5,13,10,0.96)
        );

        border: 1px solid rgba(0,255,153,0.3);
        border-radius: 22px;

        box-shadow:
            0 0 25px rgba(0,255,153,0.10),
            inset 0 0 20px rgba(0,255,153,0.025);

        transition: all 0.35s ease;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(0,255,153,0.65);
        box-shadow: 0 0 35px rgba(0,255,153,0.2);
    }

    /* TEXT */

    .stApp h2,
    .stApp h3 {
        color: #00ff99 !important;
    }

    .stApp p,
    .stApp label {
        color: #d9f5e8;
    }

    /* INPUT FIELDS */

    .stTextInput input {
        background: #0b1711 !important;
        color: white !important;
        border: 1px solid #245b43 !important;
        border-radius: 10px !important;
        padding: 13px !important;
        transition: all 0.3s ease;
    }

    .stTextInput input:focus {
        border: 1px solid #00ff99 !important;
        box-shadow: 0 0 12px rgba(0,255,153,0.35) !important;
    }

    .stTextInput input::placeholder {
        color: #789588 !important;
    }

    /* BUTTONS */

    .stFormSubmitButton button {
        background: linear-gradient(90deg, #00c878, #00ff99);
        color: #001b11 !important;
        border: none;
        border-radius: 10px;
        font-weight: 800;
        min-height: 48px;
        transition: all 0.3s ease;
    }

    .stFormSubmitButton button:hover {
        background: linear-gradient(90deg, #00ff99, #00d9ff);
        box-shadow: 0 0 18px rgba(0,255,153,0.55);
        transform: translateY(-3px);
    }

    .stFormSubmitButton button:active {
        transform: scale(0.96);
    }

    /* TABS */

    .stTabs [data-baseweb="tab-list"] {
        background: #08130e;
        border-radius: 12px;
        padding: 5px;
        gap: 5px;
    }

    .stTabs [data-baseweb="tab"] {
        color: #a7cbb9 !important;
        border-radius: 9px;
        transition: all 0.3s ease;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(0,255,153,0.15) !important;
        color: #00ff99 !important;
    }

    /* FOOTER */

    .auth-footer {
        text-align: center;
        color: #779889;
        font-size: 13px;
        padding: 20px;
    }

    /* ACCESSIBILITY */

    @media (prefers-reduced-motion: reduce) {
        *,
        *::before,
        *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }

    </style>

    <div class="leaf leaf1">🌿</div>
    <div class="leaf leaf2">🍃</div>
    <div class="leaf leaf3">🌱</div>
    <div class="leaf leaf4">🍀</div>

    """, unsafe_allow_html=True)

    # PROJECT HEADING

    st.markdown("""
    <div class="auth-title">🌿 LEAFCARE-AI</div>
    <div class="auth-subtitle">PLANT PROBLEM DETECTION</div>
    <div class="auth-tagline">Smarter Care. Greener Tomorrow.</div>
    """, unsafe_allow_html=True)

    # LOGIN CARD

    left, center, right = st.columns([1, 1.5, 1])

    with center:

        with st.container(border=True):

            login_tab, register_tab = st.tabs([
                "🔐 Login",
                "📝 Create Account"
            ])

            # LOGIN

            with login_tab:

                st.subheader("Welcome Back!")

                st.write("Sign in to continue to LEAFCARE-AI.")

                with st.form("login_form"):

                    username = st.text_input(
                        "Username",
                        placeholder="Enter your username"
                    )

                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password"
                    )

                    login_button = st.form_submit_button(
                        "LOGIN →",
                        use_container_width=True
                    )

                    if login_button:

                        if not username.strip() or not password:

                            st.warning(
                                "Please enter username and password."
                            )

                        elif login_user(username.strip(), password):

                            st.session_state.authenticated = True
                            st.session_state.username = username.strip()

                            st.success("Login successful!")
                            st.rerun()

                        else:

                            st.error(
                                "Incorrect username or password."
                            )

            # REGISTRATION

            with register_tab:

                st.subheader("Create Your Account")

                st.write("Join LEAFCARE-AI today.")

                with st.form("register_form"):

                    new_username = st.text_input(
                        "Choose Username",
                        placeholder="Enter username"
                    )

                    email = st.text_input(
                        "Email Address",
                        placeholder="Enter your email"
                    )

                    new_password = st.text_input(
                        "Create Password",
                        type="password",
                        placeholder="Minimum 8 characters"
                    )

                    confirm_password = st.text_input(
                        "Confirm Password",
                        type="password",
                        placeholder="Re-enter password"
                    )

                    register_button = st.form_submit_button(
                        "CREATE ACCOUNT →",
                        use_container_width=True
                    )

                    if register_button:

                        new_username = new_username.strip()
                        email = email.strip().lower()

                        if not all([
                            new_username,
                            email,
                            new_password,
                            confirm_password
                        ]):

                            st.warning("Please fill in all fields.")

                        elif not re.fullmatch(
                            r"[A-Za-z0-9_]{3,20}",
                            new_username
                        ):

                            st.warning(
                                "Username must contain 3–20 "
                                "letters, numbers or underscores."
                            )

                        elif not re.fullmatch(
                            r"[^@\s]+@[^@\s]+\.[^@\s]+",
                            email
                        ):

                            st.warning(
                                "Please enter a valid email address."
                            )

                        elif len(new_password) < 8:

                            st.warning(
                                "Password must contain at least 8 characters."
                            )

                        elif new_password != confirm_password:

                            st.error("Passwords do not match.")

                        else:

                            success, message = register_user(
                                new_username,
                                email,
                                new_password
                            )

                            if success:

                                st.success(message)

                                st.info(
                                    "Your account is ready! "
                                    "Please go to the Login tab."
                                )

                            else:

                                st.error(message)

    # FOOTER

    st.markdown("""
    <br>
    <div class="auth-footer">
        🌱 LEAFCARE-AI | CSE (AIML) Mini Project
        <br><br>
        Powered by Artificial Intelligence
    </div>
    """, unsafe_allow_html=True)
