#pragma once

class Vec4
{
public:
	double x, y, z, w;

	Vec4()
		: x(0)
		, y(0)
		, z(0)
		, w(0)
	{}
	Vec4(double x, double y, double z, double w)
		: x(x)
		, y(y)
		, z(z)
		, w(w)
	{}

	Vec4 operator+(const Vec4& other) const
	{
		return Vec4(x + other.x, y + other.y, z + other.z, w + other.w);
	}

	Vec4 operator-(const Vec4& other) const
	{
		return Vec4(x - other.x, y - other.y, z - other.z, w - other.w);
	}

	Vec4 operator*(double scalar) const
	{
		return Vec4(x * scalar, y * scalar, z * scalar, w * scalar);
	}

	Vec4 operator/(double scalar) const
	{
		return Vec4(x / scalar, y / scalar, z / scalar, w / scalar);
	}

	friend Vec4 operator*(double scalar, const Vec4& v)
	{
		return Vec4(v.x * scalar, v.y * scalar, v.z * scalar, v.w * scalar);
	}

	double dot(const Vec4& other) const
	{
		return x * other.x + y * other.y + z * other.z + w * other.w;
	}
};