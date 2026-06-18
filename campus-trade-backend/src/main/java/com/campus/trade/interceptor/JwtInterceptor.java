package com.campus.trade.interceptor;

import com.campus.trade.util.JwtUtils;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;
import org.springframework.web.servlet.HandlerInterceptor;

@Component
public class JwtInterceptor implements HandlerInterceptor {

    @Autowired
    private JwtUtils jwtUtils;

    @Override
    public boolean preHandle(HttpServletRequest request, HttpServletResponse response, Object handler) throws Exception {
        // Always allow OPTIONS (CORS preflight)
        if ("OPTIONS".equals(request.getMethod())) {
            return true;
        }

        String uri = request.getRequestURI();

        // Public GET endpoints that anyone can access
        if ("GET".equals(request.getMethod())) {
            if (uri.equals("/api/category")) return true;
            if (uri.startsWith("/api/goods/") && !uri.equals("/api/goods/my")) return true;
            if (uri.startsWith("/api/review/")) return true;
        }

        // JWT validation
        String token = request.getHeader("Authorization");
        if (token != null && token.startsWith("Bearer ")) {
            token = token.substring(7);
            if (jwtUtils.validate(token)) {
                Long userId = jwtUtils.getUserId(token);
                request.setAttribute("userId", userId);
                return true;
            }
        }
        response.setContentType("application/json;charset=UTF-8");
        response.setStatus(401);
        response.getWriter().write("{\"code\":401,\"message\":\"未登录或登录已过期\"}");
        return false;
    }
}
