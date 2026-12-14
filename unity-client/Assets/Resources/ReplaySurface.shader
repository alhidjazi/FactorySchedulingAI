Shader "FactoryReplay/Surface"
{
    Properties { _Color ("Color", Color) = (1,1,1,1) }
    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            float4 _Color;
            struct Input { float4 vertex : POSITION; float3 normal : NORMAL; };
            struct Varying { float4 position : SV_POSITION; float3 normal : TEXCOORD0; };
            Varying vert(Input v) {
                Varying o;
                o.position = UnityObjectToClipPos(v.vertex);
                o.normal = UnityObjectToWorldNormal(v.normal);
                return o;
            }
            fixed4 frag(Varying i) : SV_Target {
                float direct = saturate(dot(normalize(i.normal), normalize(float3(-0.6, 0.9, -0.4))));
                return fixed4(_Color.rgb * (0.59 + direct * 0.41), 1);
            }
            ENDCG
        }
    }
}
